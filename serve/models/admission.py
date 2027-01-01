"""Admission policies for the native loaders. Model recognition and validation belong to the binary."""
import os
import platform
from math import ceil

from serve.engine.flags import checkpoint_base_mib
from serve.local import Problem
from serve.models import ampere, chat_protocol, dialect_for
from serve.models.ampere import MIB


def protocol(meta, files):
    from tools.tokenizer import PRE_PATTERNS
    from jinja2 import TemplateError
    import json
    kv = meta['gguf_kv']
    pre = json.loads(files.get('tokenizer.json', b'{}')).get('pre', 'qwen35')
    if pre not in PRE_PATTERNS and pre not in ('qwen35', 'qwen4', 'ernie55', 'museglimmer'):
        raise Problem('unsupported_feature', 'Unknown tokenizer preprocessor; use a compatible converter')
    if 'tokenizer.ggml.pre' in kv and kv['tokenizer.ggml.pre'] != pre:
        raise ValueError('tokenizer preprocessor disagrees with the pack metadata')
    source = files.get('chat_template.jinja', b'').decode()
    dialect = dialect_for(kv['general.architecture'], source, chat_protocol(kv))
    chat = bool(source.strip()) or dialect.has_builtin_template
    features = ['completion']
    if chat:
        try:
            dialect.template(source)
        except TemplateError as exc:
            raise ValueError('invalid chat template') from exc
        features.extend(('chat', 'responses'))
        if dialect.caps['supports_tool_calls']:
            features.append('tools')
        if dialect.reasoning_close or dialect.caps['supports_reasoning_effort']:
            features.append('reasoning')
    return dialect.name, pre, features


def _optimized(args, result, profile, modern, win_small_wddm: bool = False):
    prefill = 'auto:2048' if (win_small_wddm and args.scenario in ('interactive', 'low-ram')) else 'auto'
    flags = ['--kv', 'int8', '--kv-resident', str(result.kv_resident), '--prefill', prefill]
    if result.drafter:
        flags += ['--drafter', result.drafter]
        if modern and result.drafter == 'dflash2':
            flags += ['--dflash2-weights', 'bf16']
    local = not args.gpu_mode
    if profile:
        if local:
            flags += ['--vram-elastic', '--vram-segment-mib', '128']
        flags.append('--resident-experts')
    interactive = args.scenario in ('agent', 'interactive')
    if args.short_read is not None or (interactive and local):
        flags += ['--short-read', args.short_read or 'auto']
    if args.adapt_swaps is not None:
        flags += ['--adapt-swaps', str(args.adapt_swaps)]
    if args.no_branch_cache:
        flags += ['--prompt-cache-every', '0']
    exp = ['safe_start=1']
    if not args.reproducible and args.scenario != 'benchmark' and local:
        exp.append('elastic_auto=1')
        if profile:
            if args.adapt_swaps is None:
                exp.append('swap_auto=1')
            if args.pool_workers is None and not args.inspect:
                exp.append('pool_auto=1')
        if args.spec is None and result.drafter == 'dflash2':
            exp.append('draft_auto=1')
        if interactive:
            exp.append('own_prefill=1')
    balance = (local and not args.reproducible and interactive and profile and not args.dm_a3b
               and not args.q8_index and (args.max_running or 1) == 1 and args.adapt_swaps != 0
               and (result.spec < 2 or result.drafter == 'dflash2'))
    if args.queue_cost or (args.queue_cost is None and balance):
        exp.append('queue_cost=1')
    for key in ('vram_value', 'q8_index', 'dm_a3b', 'ampere_top8'):
        if getattr(args, key):
            exp.append(key + '=1')
    return flags + ['--exp', ','.join(exp)]


def _state_bytes(g, layers):
    state, rank = g['ssm.state_size'], g['ssm.time_step_rank']
    channels = state * (2 * g['ssm.group_count'] + rank)
    return layers * (state * rank * state + channels * (g['ssm.conv_kernel'] - 1)) * 4


def _muse_chunk(g):
    return 256 if g.get('native_gguf') else 2048


def _journal(g, layers, context, tile, kv, resident):
    dim, heads = g['attention.key_length'], g['attention.head_count_kv']
    compact, refined = kv == 'hybrid-kvarn3-qjl', kv == 'hybrid-kvarn7v6'
    tail = 2048 if compact else 4096
    hot = min(context, 128 + tail + 2 * tile)
    pages = max(0, ((context - 1) // tile * tile - tail - 128) // 128)
    bits = 7 if compact else 13 if refined else 8
    record = 128 * dim * bits // 8 + 6 * (128 + dim) + (256 if compact else 0)
    near = min(pages, resident // 128) if resident else pages
    fp16 = min(hot, 128) if refined else hot
    journal = 4 * dim * fp16 + 2 * (dim // 32) * 34 * (hot - fp16)
    gpu = layers * heads * (journal + record * near)
    if compact and pages:
        gpu += 4 * dim * (dim + tile * g['attention.head_count'])
    far = pages - near
    if far:
        cache = min(far, max(1, near // 4))
        gpu += (pages + cache * layers) * heads * record + 8 * layers * heads * pages * dim
        gpu += 4 * (layers * (3 * pages + 2 * cache + 2 + 32 * dim) + pages * 128 + 64 * ((pages + 31) // 32)) + 256
    return gpu, pages * layers * heads * record if far else 0


def _cache(arch, g, layers, context, resident, kv='fp16'):
    """Device and pinned host state per slot, before device page rounding."""
    if arch in ('qwen35', 'qwen35moe'):
        recurrent = g.get('attention.recurrent_layers', ())
        full = layers - sum(recurrent) if len(recurrent) == layers else layers // g['full_attention_interval']
        if arch == 'qwen35' and kv in ('hybrid-kvarn4', 'hybrid-kvarn7v6'):
            device, _ = _journal(g, full, context, 4096, kv, 0)
            return device + _state_bytes(g, layers - full), 0
        pair = 2 if arch == 'qwen35' and kv in ('rotated', 'rotated-lsa') else 4
        cell = full * g['attention.head_count_kv'] * g['attention.key_length'] * pair
        cells = min(context, resident or context)
        return cells * cell + _state_bytes(g, layers - full), context * cell if cells < context else 0
    window = min(context, g.get('attention.sliding_window', context))
    if arch in ('gemma4', 'inkling2', 'museglimmer'):
        pattern = g['attention.sliding_window_pattern']
        if len(pattern) != layers or any(v not in (0, 1) for v in pattern):
            raise ValueError('invalid sliding-window pattern')
        local = sum(pattern)
        heads, dim = g['attention.head_count_kv'], g['attention.key_length']
        if arch == 'museglimmer':
            # kv_cell_bytes: each K or V includes inline scales and is aligned to 16 bytes.
            if kv == 'int8':
                cell = heads * (dim + 2 * (dim // 64))
            elif kv == 'nvfp4':
                cell = heads * (dim // 2 + dim // 16)
            else:
                cell = heads * dim * (1 if kv in ('fp8', 'rotated', 'rotated-lsa') else 2)
            cell = (cell + 15) // 16 * 16
            swa = 2 * heads * dim if kv in ('nvfp4', 'rotated', 'rotated-lsa') else cell
            # A window plus one full prompt chunk, aligned to both 32- and 48-row tiles.
            ring = (g['attention.sliding_window'] + _muse_chunk(g) + 95) // 96 * 96
            if kv.startswith('hybrid-kvarn'):
                device, pinned = _journal(g, layers - local, context, _muse_chunk(g), kv, resident)
                return device + 2 * swa * ring * local, pinned
            return 2 * (swa * ring * local + cell * context * (layers - local)), 0
        if arch == 'inkling2':
            # loop_visits(), visit_cells() and session_bytes(): each pass has independent KV and convolution rings.
            extra = g['loop.count'] - 1
            core = pattern[g['loop.start']:g['loop.end']]
            visits = layers + extra * len(core)
            local += extra * sum(core)
            ring = (16 + g['shortconv.l_cache'] - 1) * (2 * heads * dim + 2 * g['embedding_length']) * 4
            routed = 320 * g['expert_used_count'] * 4
            cells = (window + 16) * local + context * (visits - local)
            return 4 * cells * heads * dim + visits * (ring + routed), 0
        full = g.get('attention.head_count_kv_full', heads) * g.get('attention.key_length_full', dim)
        # Gemma's window also holds a full prompt chunk. k_eq_v shares one full-attention cache.
        full_cell = 2 if g.get('attention.k_eq_v') else 4
        return 4 * (g['attention.sliding_window'] + 2048) * local * heads * dim + full_cell * context * (layers - local) * full, 0
    index = g['attention.indexer.key_length']
    if arch == 'deepseek41':
        # FP8 window plus compressed rows. Budget the latter as FP8 even for FP4 layers.
        row = g['attention.key_length'] + g['rope.dimension_count'] + 16
        count = sum(ceil(context / r) for r in g['attention.compress_ratios'] if r)
        return layers * window * row + count * (row + index + 4), 0
    # Latent rows and index keys. An upper estimate: not every layer retains every position.
    latent = max(g['attention.kv_lora_rank'], g.get('mla.kv_lora_rank', 0))
    row = (latent + index + g.get('rope.dimension_count', 0)) * 2 + 16
    return context * layers * row, 0


def _generic(args, arch, g, layers, sizes, tensors, free, fractions, available, vision_bytes, spec, kv, adapter,
             native_context, host_floor_mib, reserve):
    dense_stack = arch in ('qwen35', 'qwen35moe')
    tiered = arch == 'museglimmer' and kv == 'hybrid-kvarn4-lsa'
    if kv.startswith('hybrid-kvarn') and len(free) != 1:
        raise Problem('unsupported_feature', 'Hybrid KV requires a single GPU')
    if tiered and (args.max_running or 1) != 1:
        raise Problem('unsupported_feature', 'Tiered KV requires one running slot')
    if tiered and args.kv_resident and (args.kv_resident < 4096 or args.kv_resident % 128 or
                                     (args.max_context and args.kv_resident > args.max_context)):
        raise Problem('unsupported_feature', '--kv-resident must be 4096..context in groups of 128')
    if args.kv_resident is not None and not (dense_stack or tiered):
        raise Problem('unsupported_feature', '--kv-resident is unavailable for this adapter')
    if arch == 'qwen35' and kv in ('rotated', 'rotated-lsa', 'hybrid-kvarn4', 'hybrid-kvarn7v6') and (
            args.kv_resident or len(free) != 1 or g['attention.key_length'] != 256):
        raise Problem('unsupported_feature', 'Rotated KV needs one dense Qwen GPU, 256-wide heads and no --kv-resident')
    if arch == 'qwen35moe' and args.gpu_mode:
        raise Problem('unsupported_feature', 'This expert stack requires a single GPU')
    if arch == 'glm5next' and spec >= 2 and (spec != 2 or not sizes.get('mtp/experts')):
        raise Problem('unsupported_feature', 'The next-token block requires MTP weights and --spec 2')
    if dense_stack and spec >= 2:
        if not ('mtp.fc.weight' in tensors or 'dflash.fc.0.weight' in tensors):
            raise Problem('unsupported_feature', 'No drafter weights in pack; use --spec 0')
        if arch == 'qwen35moe' and ('dflash.fc.0.weight' in tensors or not sizes.get('mtp/experts')):
            raise Problem('unsupported_feature', 'This expert stack needs MTP with its own experts')
    single_slot = adapter['max_slots'] == 1
    slots = args.max_running or 1
    resident = args.kv_resident or 0
    if resident and args.gpu_mode == 'peer':
        raise Problem('unsupported_feature', 'Prompt staging with peer requires resident KV')
    flags = []
    if (dense_stack or tiered) and args.kv_resident is not None:
        flags += ['--kv-resident', str(resident)]
    if not single_slot:
        flags += ['--max-running', str(slots)]
    embed = tensors.get('token_embd.weight', {}).get('bytes', 0)
    # Muse indexes the STQ projections in the tensor table itself. Its embedded tower is staged in host RAM.
    muse = arch == 'museglimmer'
    weights = sum(t['bytes'] for n, t in tensors.items() if n != 'token_embd.weight'
                  and t.get('section', 'gguf') not in ('engram', 'experts') and not (muse and n.startswith(('v.', 'dflash.')))
                  and (spec >= 2 or not n.startswith(('assistant.', 'mtp.', 'dflash.', 'dspark.'))))
    weights += sizes.get('dense', 0) + (0 if muse else sizes.get('stq', 0))
    experts = sizes.get('experts', 0)
    # The resident hybrid allocates its entire expert section on device. Other adapters
    # have pageable tiers: leave a working set for staging, not the full file size.
    tier = min(512 * MIB, experts)
    spill_to_ram = arch == 'inkling2'
    if spill_to_ram:
        # Its prompt arena must fit the largest spilled layer, not an average expert blob.
        tier = sizes['experts.max_layer_bytes']
        head = tensors['output.weight']['bytes']
        weights -= head - head // 64 * 34  # BF16 to Q8_0 during native load
    elif arch == 'gemma4' and experts:
        tier = 2 * sizes['experts.max_layer_bytes']
    if dense_stack:
        weights += experts
        tier = 0
    host = (host_floor_mib + checkpoint_base_mib(args.scenario)) * MIB + embed
    if not dense_stack and not spill_to_ram:
        host += min(1024 * MIB, experts)
    host += vision_bytes
    draft = 0
    if spec >= 2 and not muse:
        draft = sum(v for k, v in sizes.items() if k.startswith(('mtp/', 'dspark', 'dfly')))
    elif spec >= 2:
        # DFlash lives on the main card even in a split. Count indexed payloads once, whether
        # embedded or in a v3 companion. Norms and convolution bases expand from BF16 to F32.
        draft = sum(t['bytes'] * (2 if t.get('type') == 'BF16' and len(t['shape']) != 2 else 1)
                    for name, t in tensors.items() if name.startswith('dflash.'))
        if g.get('dflash.block_count'):
            # The drafter keeps FP16 rings independent of the target KV format, plus a batch window.
            draft += (4 * g['dflash.block_count'] * (g['dflash.sliding_window'] + 64)
                      * g['dflash.attention.head_count_kv'] * g['dflash.attention.key_length'])
    fixed = (reserve + 1024 + 16 * slots) * MIB + tier
    split = args.gpu_mode == 'split'
    # Admission checks the joint lower bounds, not a GPU placement. Count sparse selector rows
    # alongside movable projections, never the head or the dense parts of the drafter.
    movable = 0
    if muse and not split and len(free) == 1:
        movable = sum(t['bytes'] for name, t in tensors.items()
                      if name.startswith('blk.') and name.endswith('.weight') and len(t['shape']) == 2)
        if spec >= 2:
            movable += sum(tensors[name]['bytes'] for name in ('dflash.selector.pred', 'dflash.selector.succ')
                           if name in tensors)
        limit = getattr(args, 'resident_budget_gib', None)
        if limit is not None:
            movable = min(movable, max(0, int(limit * 1024 * MIB) - embed))

    def price(n, *, allow_streaming=True):
        state, pinned = _cache(arch, g, layers, n, resident, kv)
        if muse and not split and kv in ('fp8', 'int8', 'nvfp4'):
            # ATX carves the two planes from dead projection buffers. Older workers and mixed
            # layouts stage in the two FP32 embedding planes instead.
            pair = 4 * g['attention.head_count_kv'] * g['attention.key_length']
            idle = adapter.get('idle_stage_cells')
            reused = idle * pair if idle is not None else 8 * _muse_chunk(g) * g['embedding_length']
            state += max(0, n * pair - reused)
        if arch == 'qwen35' and spec >= 2 and 'mtp.fc.weight' in tensors and 'dflash.fc.0.weight' not in tensors:
            # MTP has an independent FP16 attention layer, even with compact target cells.
            state += 4 * n * g['attention.head_count_kv'] * g['attention.key_length']
        # The shared pool guarantees one full context, not a full context per idle session.
        stack = weights + state * (1 if muse and not split else slots)
        costs = []
        for i, fraction in enumerate(fractions):
            if split:
                part = ceil(stack * fraction)
            elif not i:
                part = stack
            else:
                part = ceil(stack * fraction) if dense_stack else 0
            costs.append(ceil((fixed + part + (0 if i else draft)) / MIB))
        host_spill = 0
        if movable and allow_streaming:
            # Don't make a snapshot of free VRAM the server's minimum-free threshold: either tier can absorb
            # a change in desktop usage until the engine starts. The two minima use the other tier's capacity.
            host_room = max(0, available * MIB - host - slots * pinned)
            host_spill = max(0, fixed + stack + draft - free[0] * MIB)
            costs[0] = ceil((fixed + stack + draft - min(movable, host_room)) / MIB)
        if spill_to_ram:
            # Missing expert homes must be pinned, not demand-paged. Never combine different GPUs' KV budgets.
            room = sum(max(0, avail - need) for avail, need in zip(free, costs)) * MIB
            host_spill = max(0, experts - room)
        return costs, ceil((host + slots * pinned + host_spill) / MIB)

    context = args.max_context
    if not context:
        lo, hi = 1, g['context_length'] // 1024
        while lo < hi:
            mid = (lo + hi + 1) // 2
            costs, ram = price(mid * 1024, allow_streaming=False)
            if ram <= available and all(c <= room for c, room in zip(costs, free)):
                lo = mid
            else:
                hi = mid - 1
        context = lo * 1024
        # Don't grow an automatic context by pushing the entire model across PCIe. If streaming is
        # unavoidable, start with the binary's own default. Explicit context sizes are never changed.
        if movable and native_context:
            context = max(context, min(native_context, g['context_length']))
    if tiered and resident > context:
        raise Problem('unsupported_feature', '--kv-resident exceeds the chosen context')
    costs, ram = price(context)
    return context, reserve, costs, ram, flags


def budget(args, pack, meta, sizes, cards, available, modern, adapter, defaults):
    arch, layers, experts = pack['arch'], pack['layers'], pack['experts']
    requested_kv = getattr(args, 'kv', None)
    requested_atx = getattr(args, 'atx_activations', None)
    prefill = getattr(args, 'dense_prefill', None)
    draft_mode = getattr(args, 'dense_draft', None)
    if draft_mode and (arch != 'museglimmer' or (args.spec is not None and not 2 <= args.spec <= 16)):
        raise Problem('unsupported_feature', '--dense-draft needs Muse Glimmer with a 2..16 row verification window')
    atx = pack.get('atx_activations') if arch == 'museglimmer' else None
    prefix = pack['prefix'] + '.'
    g = {k[len(prefix):]: v for k, v in meta['gguf_kv'].items() if k.startswith(prefix)}
    g.update(meta.get('geometry') or {})
    limit = g['context_length']
    if type(limit) is not int or not 1024 <= limit < (1 << 31) - 8:
        raise ValueError('invalid context_length')
    if args.max_context and not 1024 <= args.max_context <= limit:
        raise Problem('unsupported_feature', f'--max-context must be 0 or 1024..{limit}')
    if args.kv_resident is not None and not 0 <= args.kv_resident <= limit:
        raise Problem('unsupported_feature', f'--kv-resident must be in 0..{limit}')
    if args.spec is not None and not 0 <= args.spec <= 2**31 - 1:
        raise Problem('unsupported_feature', 'Invalid speculation window')
    if (args.max_running or 1) > adapter['max_slots']:
        raise Problem('unsupported_feature', f"This adapter accepts at most {adapter['max_slots']} running slots")
    vision = args.vision != 'off' and pack.get(
        'vision', (bool(sizes.get('vision/mmproj')) or bool(g.get('vision.block_count'))) and adapter['vision'])
    if args.vision == 'on' and not vision:
        raise Problem('unsupported_feature', 'Dynamic vision requires an image adapter and a projector')
    vision_bytes = sizes.get('vision/mmproj', 0) if vision else 0
    if vision and arch == 'museglimmer':
        vision_bytes += sum(t['bytes'] for n, t in meta['tensors'].items() if n.startswith('v.'))
    free = tuple(min(c['free_mib'], c['capacity_mib']) for c in cards)
    # A larger runtime reserve is not available for offloaded weights or pinned history.
    host_floor_mib = max(ampere.MIN_HOST_MIB, getattr(args, 'ram_reserve_mib', None) or 0)
    fractions = tuple(c['share'] for c in cards)
    if args.vram_reserve_mib is not None and not 0 <= args.vram_reserve_mib < min(c['capacity_mib'] for c in cards):
        raise Problem('unsupported_feature', 'Invalid --vram-reserve-mib for selected GPU capacity')
    dense = not experts and arch in ('museglimmer', 'qwen35', 'gemma4')
    reserve = args.vram_reserve_mib
    if dense:
        # The binary knows which driver hosts the GPU (notably WSL2). Older workers
        # have no reserve fields in --gpu-plan: pass the resolved value to them.
        if 'min_vram_reserve_mib' in defaults:
            floor, default = defaults['min_vram_reserve_mib'], defaults['vram_reserve_mib']
        else:
            paging = os.name == 'nt' or any(s in platform.release().lower() for s in ('microsoft', 'wsl'))
            floor, default = (256, 384) if paging else (128, 256)
        if reserve is None:
            reserve = default
        if reserve < floor:
            raise Problem('unsupported_feature', f'--vram-reserve-mib must be at least {floor} MiB')
    elif reserve is None and arch != 'qwen4exp':
        reserve = max(768, min(1536, min(free) // (8 if args.scenario == 'interactive' else 10)))
    profile = f'{arch}-{layers}x{experts}' if experts and arch != 'qwen35moe' else ''
    if args.expert_profile and not profile:
        raise Problem('unsupported_feature', 'This adapter does not use a ranked expert tier')
    if arch == 'qwen4exp':
        if args.gpu_mode and (args.queue_cost or args.vram_value or args.dm_a3b or args.adapt_swaps is not None):
            raise Problem('unsupported_feature', 'Local adaptive scheduling requires a single GPU')
        if args.ampere_top8 and experts != 256:
            raise Problem('unsupported_feature', '--ampere-top8 needs 256 experts')
        if modern and args.gpu_mode and modern['expert_quant'].lower() == 'mxfp8':
            raise Problem('unsupported_feature', 'This expert layout requires a single GPU')
        result = ampere.plan(meta, sizes, cards[0]['capacity_mib'], free[0], available, scenario=args.scenario,
                             context=args.max_context, kv_resident=args.kv_resident, spec=args.spec,
                             reserve_mib=args.vram_reserve_mib, vision='on' if vision else 'off', q8_index=args.q8_index,
                             slots=args.max_running or 1, mode=args.gpu_mode or '', fractions=fractions, device_free=free,
                             modern=modern, host_floor_mib=host_floor_mib)
        flags = _optimized(args, result, profile, modern,
                           win_small_wddm=(os.name == 'nt' and cards[0]['capacity_mib'] <= 12800))
        if args.max_running:
            flags += ['--max-running', str(args.max_running)]
        context, reserve, costs, ram = result.context, result.reserve_mib, result.device_mib, result.host_mib
        spec, kv, drafter = result.spec, 'int8', result.drafter
    else:
        if (args.short_read is not None or args.adapt_swaps is not None or args.queue_cost or args.vram_value
                or args.dm_a3b or args.q8_index or args.ampere_top8 or args.no_branch_cache):
            raise Problem('unsupported_feature', 'This adapter has no local expert scheduler, verify reads or branch cache controls')
        spec = (16 if draft_mode else defaults['spec']) if args.spec is None else args.spec
        if atx and spec > 16:
            raise Problem('unsupported_feature', 'Muse Glimmer ATX supports --spec up to 16')
        lookup = draft_mode == 'lookup' or (draft_mode == 'auto' and not pack['dflash2'])
        if arch == 'museglimmer' and spec >= 2 and not pack['dflash2'] and not lookup:
            raise Problem('unsupported_feature', 'No DFlash 2 drafter in this pack; use --spec 0')
        kv = requested_kv or defaults['kv'] or 'adapter'
        if atx and kv == 'int8' and pack.get('inline_int8_kv'):
            # No context-sized staging planes for this binary/pack. The live tiles are in shared memory.
            adapter = dict(adapter, idle_stage_cells=limit)
        elif atx and 'idle_stage_cells' in pack:
            adapter = dict(adapter, idle_stage_cells=pack['idle_stage_cells'])
        def price(width):
            return _generic(args, arch, g, layers, sizes, meta['tensors'], free, fractions, available,
                            vision_bytes, width, kv, adapter, defaults.get('max_context'), host_floor_mib, reserve)
        context, reserve, costs, ram, flags = price(0 if lookup else spec)
        if draft_mode == 'auto' and not lookup:
            plain = price(0)
            # No acceptance history at first load. A smaller context or more host
            # traffic cannot be justified by an unmeasured proposal hit rate.
            if context < plain[0] or ram > plain[3] or ram > available or any(c > f for c, f in zip(costs, free)):
                lookup = True
                context, reserve, costs, ram, flags = plain
        if draft_mode:
            flags += ['--drafter', 'lookup' if lookup else 'dflash2']
        if requested_kv is not None:
            flags += ['--kv', requested_kv]
        if requested_atx is not None:
            flags += ['--atx-activations', requested_atx]
        if prefill:
            flags += ['--dense-prefill', prefill]
        drafter = 'lookup' if lookup else (defaults.get('drafter') or pack.get('drafter') or 'adapter') if spec >= 2 else ''
    flags += ['--max-context', str(context)]
    if draft_mode or args.spec is not None or arch == 'qwen4exp' or (atx and pack['dflash2'] and not spec):
        flags += ['--spec', str(spec)]
    if not dense or args.vram_reserve_mib is not None or 'min_vram_reserve_mib' not in defaults:
        flags += ['--vram-reserve-mib', str(reserve)]
    if spec < 2:
        spec = 0
    if args.pool_workers is not None:
        flags += ['--pool-workers', str(args.pool_workers)]
    if getattr(args, 'resident_budget_gib', None) is not None:
        flags += ['--resident-budget-gib', f'{args.resident_budget_gib:g}']
    if getattr(args, 'ram_reserve_mib', None) is not None:
        flags += ['--ram-reserve-mib', str(args.ram_reserve_mib)]
    if args.reproducible:
        flags.append('--reproducible')
    for card, cost in zip(cards, costs):
        card['load_mib'] = max(cost, args.min_free_vram_mib or 0)
        card['reserve_mib'] = reserve
    ranked = layers
    if arch in ('hy4flash', 'glm5next'):
        ranked -= g.get('nextn_predict_layers', 0)
    if arch == 'hy4flash':
        ranked -= g['leading_dense_block_count']
    elif arch == 'ernie55':
        ranked -= g['first_k_dense_replace']
    return dict(context=context, context_limit=limit, host_mib=max(ram, (args.min_free_ram_gib or 0) * 1024),
                profile=profile, profile_layers=ranked,
                vision=vision, kv=kv, drafter=drafter, spec=spec, flags=flags,
                **({'atx_activations': requested_atx or 'fp16'} if atx else {}),
                **({'dense_prefill': prefill} if prefill else {}),
                **({'attention': 'adaptive-lsa' if kv == 'hybrid-kvarn4-lsa' else 'bounded-lsa' if kv.endswith('-lsa') else 'full'}
                   if kv in ('rotated', 'rotated-lsa', 'fp16-lsa') or kv.startswith('hybrid-kvarn') else {}),
                phases=dict(
                    devices=[dict(index=c.get('index', i), reserve_mib=reserve, total_mib=cost)
                             for i, (c, cost) in enumerate(zip(cards, costs))],
                    host=dict(
                        os_floor_mib=host_floor_mib,
                        checkpoint_pool_mib=checkpoint_base_mib(args.scenario),
                        checkpoint_pool_auto=args.scenario != 'benchmark',
                        embed_mib=(meta.get('tensors', {}).get('token_embd.weight', {}).get('bytes', 0) + (1 << 20) - 1) >> 20,
                        vision_mib=ceil(vision_bytes / MIB),
                        total_mib=max(ram, (args.min_free_ram_gib or 0) * 1024),
                    ),
                ))
