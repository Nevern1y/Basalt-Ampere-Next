"""QSA/GDN pack admission. The native loader makes the final CUDA allocation decision."""
from dataclasses import dataclass

from serve.engine.flags import checkpoint_base_mib

MIB = 1 << 20
MIN_HOST_MIB = 4096  # admission floor even if the engine's runtime guard is set lower
STREAM_MIN = 20480  # qsa_kv_resident_min(): the stream resolver needs the entire working set
WINDOW_MAX = 8      # kVerifySegMaxT


@dataclass(frozen=True)
class Plan:
    context: int
    kv_resident: int
    spec: int
    drafter: str
    reserve_mib: int
    load_mib: int
    host_mib: int
    profile_key: str
    vision: bool
    device_mib: tuple[int, ...]


def plan(meta: dict, sizes: dict[str, int], total_mib: int, free_mib: int, available_mib: int, *,
         scenario: str, context: int = 0, kv_resident: int | None = None, spec: int | None = None,
         reserve_mib: int | None = None, vision: str = 'auto', q8_index: bool = False, slots: int = 1,
         mode: str = '', fractions: tuple[float, ...] = (1.,), device_free: tuple[int, ...] = (),
         modern: dict | None = None, host_floor_mib: int = MIN_HOST_MIB) -> Plan:
    """Choose ceilings, not placements. Explicit limits must fit; never truncate a request to make it fit."""
    kv = meta.get('gguf_kv') or {}
    if not isinstance(kv, dict) or kv.get('general.architecture') != 'qwen4exp':
        raise ValueError('this build requires a qwen4exp pack')

    def dim(name):
        value = kv.get('qwen4exp.' + name)
        if not isinstance(value, int) or value <= 0:
            raise ValueError(f'invalid or missing qwen4exp.{name}')
        return value

    if not 1 <= slots <= 64:
        raise ValueError('--max-running must be 1..64')
    layers = dim('block_count')
    experts = kv.get('qwen4exp.expert_count', 0)
    if not isinstance(experts, int) or experts < 0:
        raise ValueError('invalid expert_count')
    required = ['dense', 'dense.index', 'gguf']
    if not modern:
        required.append('hc8')
    if experts:
        required.extend(('experts', 'experts.layout'))
    for section in required:
        if not sizes.get(section):
            raise ValueError(f'missing pack section: {section}')
    has_vision = bool(sizes.get('vision/mmproj'))
    if vision == 'on' and not has_vision:
        raise ValueError('--vision on requires a vision/mmproj section in the pack')
    use_vision = has_vision and vision != 'off'
    limit = min(dim('context_length'), (1 << 31) - 9)
    if limit < 1024 or (context and not 1024 <= context <= limit):
        raise ValueError(f'--max-context must be 0 (auto) or 1024..{limit}')
    if kv_resident is not None and not 0 <= kv_resident <= limit:
        raise ValueError(f'--kv-resident must be 0..{limit}')
    if spec is not None and not 0 <= spec <= WINDOW_MAX:
        raise ValueError(f'--spec must be 0..{WINDOW_MAX}')
    if reserve_mib is None:
        reserve_mib = max(768, min(1536, total_mib // (8 if scenario == 'interactive' else 10)))
    if not 256 <= reserve_mib < total_mib:
        raise ValueError('--vram-reserve-mib must be at least 256 MiB and below GPU capacity')
    qsa = layers // dim('full_attention_interval')
    head = dim('attention.key_length')
    if qsa == 0 or head % 64:
        raise ValueError('unsupported QSA geometry')
    # Q8 codes + one FP16 scale per group of 64, for K and V. Streaming keeps a full host copy.
    cell = qsa * dim('attention.head_count_kv') * 2 * (head + head // 64 * 2)
    # Per-layer index keys (FP32 pooled by four), page maps, shared RoPE and image positions.
    index_per_token = qsa * (dim('attention.indexer.key_length') + 1) + 4 * dim('rope.dimension_count')
    if use_vision:
        index_per_token += 24
    tensors = meta.get('tensors') or {}
    if not isinstance(tensors, dict) or not all(isinstance(t, dict) for t in tensors.values()):
        raise ValueError('invalid pack tensor metadata')
    output = tensors.get('output.weight') or {}
    embed = (tensors.get('token_embd.weight') or {}).get('bytes', 0)
    # The native projections replace dense copies. PLE is streamed, embeddings are host mapped,
    # and HC matrices have their own 8-bit section. The C++ loader prices exact tensor layouts.
    if modern:
        static = modern['static_bytes']
    else:
        native = sum(t['bytes'] for name, t in tensors.items() if name.startswith('blk.') and '.hc_' not in name)
        static = max(native, sizes['dense']) + sizes['hc8'] + output.get('bytes', 0)
    # CUDA runtime, verifier/graphs, recurrent state and a minimal loan for prompt buffers and expert slots.
    mean_blob = sizes['experts'] // (layers * experts) if experts else 0
    loan = max(512 * MIB, 256 * mean_blob) if experts else 1536 * MIB
    fixed = static + loan + (reserve_mib + 512) * MIB
    # A streamed session has its own KV and running state. The first session's
    # state is in the existing allowance. Include convolution and draft rings
    # in the extra slots; the native loader checks exact allocations.
    if slots > 1:
        state = dim('ssm.state_size')
        rank = dim('ssm.time_step_rank')
        channels = state * (2 * dim('ssm.group_count') + rank)
        recurrent = (layers - qsa) * (state * rank * state + channels * (dim('ssm.conv_kernel') - 1)) * 4
        fixed += (slots - 1) * (recurrent + 16 * MIB)
    # Keep the host floor, staging, mapped weights and checkpoint estimate out of the streamed KV budget.
    file_floor = min(1024 * MIB, sizes.get('experts', 0))
    host = (host_floor_mib + 512) * MIB + file_floor + embed + (sizes['vision/mmproj'] if use_vision else 0)
    host += checkpoint_base_mib(scenario) * MIB
    mtp = ('mtp/dense', 'mtp/dense.index', 'mtp/experts')
    draft = ''
    draft_bytes = 0
    width = WINDOW_MAX
    has_mtp = all(sizes.get(name) for name in mtp)
    if (sizes.get('dflash2') and mode != 'split' and (mode != 'peer' or not has_mtp or q8_index)
            and (spec is None or spec >= 2)):
        df = meta.get('dflash2')
        block = df.get('block') if isinstance(df, dict) else None
        if not isinstance(block, int) or not 2 <= block <= 16:
            raise ValueError('invalid DFlash2 block in pack metadata')
        draft, width = 'dflash2', min(width, block)
        draft_bytes = sizes['dflash2'] + sizes['dflash2'] // 4
        if slots > 1:
            draft_bytes += (slots - 1) * df['layers'] * (df['window'] + 64) * df['kv_heads'] * df['head_dim'] * 4
    elif has_mtp:
        draft, draft_bytes = 'mtp', sum(sizes[name] for name in mtp)
    if spec is not None and spec >= 2 and (not draft or spec > width):
        raise ValueError('--spec requires a compatible drafter and supported window in the pack')
    # A peer holds expert slots and prompt staging, never a fraction of the main KV.
    # A split puts the head on the last stage and the MTP plus a head copy on the first.
    # Every stage has its own graph buffers, workspace, reserve and expert loan.
    free = device_free or (min(free_mib, total_mib),)
    device = free[0] * MIB
    split = mode == 'split'
    overhead = (reserve_mib + 512) * MIB + loan
    if split:
        head_bytes = modern['head_bytes'] if modern else output.get('bytes', 0)
        fixed -= overhead + head_bytes
        stage = [overhead + (head_bytes if i == len(free) - 1 else 0) for i in range(len(free))]
        if draft and len(free) == 2:
            stage[0] += 280 * MIB
            stage[1] += 160 * MIB
        if draft:
            draft_bytes += head_bytes
        device = min(int((f * MIB - s) / fraction) for f, s, fraction in zip(free, stage, fractions))
    resident = STREAM_MIN if kv_resident is None else kv_resident

    def needs(n):
        cells = min(n, max(resident, STREAM_MIN)) if resident else n
        gpu = fixed + slots * (cells * cell + n * index_per_token)
        ram = host + (slots * n * cell if cells < n else 0)
        return gpu, ram

    # Reserve most spare VRAM for experts and RAM for their hot complement. Look for the largest
    # aligned ceiling within that share. On very small budgets fall back to a wholly resident short KV.
    if spec is None:
        target = needs(context or min(limit, STREAM_MIN))[0]
        with_draft = target + (int(draft_bytes / fractions[0]) if split else draft_bytes)
        spec = width if draft and with_draft + loan // 2 <= device else 0
    if spec < 2:
        draft = ''
    elif split:
        stage[0] += draft_bytes
        device = min(device, int((free[0] * MIB - stage[0]) / fractions[0]))
    else:
        fixed += draft_bytes
    if q8_index and (draft != 'dflash2' or output.get('type') != 'Q8_0'):
        raise ValueError('--q8-index requires active DFlash2 and a Q8_0 output head')
    if not context:
        spare = max(0, device - fixed)
        host_room = max(0, available_mib * MIB - host)
        full = spare // (slots * (cell + index_per_token))
        if resident:
            cells = max(resident, STREAM_MIN)
            index_room = max(0, spare - slots * cells * cell)
            # Every advertised streamed cell pins RAM at startup, even for a short
            # command. Keep room for hot experts and branch exchange. When the
            # full complement cannot fit, leave at least a quarter of the original
            # auto share for KV. This is never applied to an explicit context.
            if experts and scenario != 'benchmark':
                missing = max(0, sizes['experts'] - (index_room + loan))
                host_room = max(host_room // 4, host_room - missing)
            streamed = min(index_room // (3 * slots * index_per_token), host_room // (3 * slots * cell))
            ceiling = max(min(cells, full), streamed)
        else:
            ceiling = full // 2
        context = min(limit, max(1024, ceiling // 1024 * 1024))
    gpu, ram = needs(context)
    load_mib, host_mib = (gpu + MIB - 1) // MIB, (ram + MIB - 1) // MIB
    slot_tip = ' or request fewer sessions' if slots > 1 else ''
    if split:
        costs = tuple((s + int(gpu * fraction) + MIB - 1) // MIB for s, fraction in zip(stage, fractions))
    else:
        costs = (load_mib,) + ((overhead + MIB - 1) // MIB,) * (len(free) - 1)
    for i, (cost, room) in enumerate(zip(costs, free)):
        if cost > room:
            raise ValueError(f'CUDA{i}: need approximately {cost} MiB free VRAM, have {room} ({cost - room} MiB short); '
                             'reduce context, disable speculation or close other GPU workloads' + slot_tip)
    if host_mib > available_mib:
        raise ValueError(f'need approximately {host_mib} MiB free RAM, have {available_mib}; reduce context or use low-ram' + slot_tip)
    if resident:
        resident = max(resident, STREAM_MIN)
        if resident >= context:
            resident = 0
    return Plan(context, resident, spec, draft, reserve_mib, costs[0], host_mib,
                f'qwen4exp-{layers}x{experts}' if experts else '', use_vision, costs)
