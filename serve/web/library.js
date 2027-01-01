"use strict";
const $ = id => document.getElementById(id);
const picker = $("picker"), remote = $("remote");
let current, checked, download, controller, lastTransfer, previousItems;
let pendingModelAction = false, offline = false, refreshId = 0;
const fields = form => Object.fromEntries(new FormData(form));
const showError = message => { $("error").textContent = message; $("error").hidden = !message; };
const mib = n => n == null ? "unknown" : `${n.toLocaleString()} MiB`;
const options = (sel, values) => values.forEach(v => sel.add(new Option(v, v)));
function config() {
  const values = fields(picker);
  values.max_context = Number(values.max_context);
  for (const key of ["max_running", "spec", "kv_resident"]) values[key] = values[key] === "" ? null : Number(values[key]);
  for (const key of ["kv", "atx_activations", "dense_prefill", "dense_draft"]) if (!values[key]) values[key] = null;
  return values;
}

async function api(path, body, signal) {
  const r = await fetch(path, {method: body ? "POST" : "GET", cache: "no-store", signal,
    headers: {"Content-Type": "application/json", "X-Basalt-Library": "1"}, body: body && JSON.stringify(body)});
  if (!r.ok) {
    const {error, details} = await r.json();
    if (details) {
      $("title").textContent = "Preflight · refused";
      $("summary").hidden = false;
      $("noselection").hidden = true;
      $("facts").replaceChildren();
      $("warnings").textContent = error.message;
      $("json").textContent = JSON.stringify(details, null, 2);
    }
    throw Error([error?.code, error?.message || r.statusText].filter(Boolean).join(": "));
  }
  return r;
}
const library = (action, body) => api(`/api/library/${action}`, body).then(r => r.json());
function act(id, fn) {
  const el = $(id);
  el.addEventListener(el.tagName === "FORM" ? "submit" : "click", async e => {
    e.preventDefault();
    const modelAction = ["picker", "switch", "load", "unload", "generate"].includes(id);
    if (modelAction && (pendingModelAction || offline)) return;
    showError("");
    const button = e.submitter || el;
    if (modelAction) {
      pendingModelAction = true;
      modelButtons();
    } else button.disabled = true;
    try { await fn(); } catch (err) { if (err.name !== "AbortError") showError(err.message); }
    finally {
      await refresh();
      if (modelAction) {
        pendingModelAction = false;
        modelButtons();
      } else if (button !== $("download")) button.disabled = false;
    }
  });
}
function execution(info) {
  const parts = [`${info.context.toLocaleString()} tokens`, `slots ${info.slots}`];
  if (info.atx_activations) parts.push(`ATX activations ${info.atx_activations}`);
  if (info.dense_tier) {
    const journal = info.kv_sink ? ` (sink=${info.kv_sink} fp16, tail=${info.kv_tail} ${info.kv_recent})` : "";
    const host = info.host_kv_bytes == null ? "" : info.host_kv_bytes ? `, ${mib(info.host_kv_bytes / 1048576)} host KV` : ", resident";
    parts.push(`dense-policy: tier=${info.dense_tier} | kv=${info.kv}${journal} | attn=${info.dense_attn}${host} | prefill=${info.dense_input} | spec=${info.dense_spec}`);
  } else {
    if (info.kv) parts.push(`KV ${info.kv}`);
    if (info.dense_prefill) parts.push(`Prompt gate/up ${info.dense_prefill}`);
    if (info.attention) parts.push(`attention ${info.attention}`);
  }
  if (info.swa_kv) parts.push(`SWA KV ${info.swa_kv}`);
  if (info.spec != null) parts.push(info.spec > 1 ? `${info.drafter || "verify"} ×${info.spec}` : "draft off");
  if (info.vision != null) parts.push(`vision ${info.vision ? "on" : "off"}`);
  if (info.expert_slots != null) parts.push(`${info.expert_slots} GPU expert slots`);
  if (info.atx_activations && Number.isFinite(info.gpu_weight_bytes)) {
    const host = info.host_weight_bytes + info.host_embedding_bytes + info.host_selector_bytes;
    parts.push(`GPU weights ${mib(Math.ceil(info.gpu_weight_bytes / 1048576))}`);
    if (Number.isFinite(host)) parts.push(`Host weights ${mib(Math.ceil(host / 1048576))}`);
  }
  return parts.join(" · ");
}
function details(plan, title) {
  $("title").textContent = title;
  $("summary").hidden = false;
  $("noselection").hidden = true;
  const rows = [["Architecture", `${plan.architecture} · ${plan.format}`], ["Backend", `${plan.backend} ${plan.version}`],
    ["Artifact", `${plan.shards} part(s) · ${mib(Math.ceil(plan.size_bytes / 1048576))}`],
    ...(plan.external_section_bytes ? [["Referenced sections", mib(Math.ceil(plan.external_section_bytes / 1048576))]] : []),
    ...(plan.cache_bytes ? [["Additional disk", mib(Math.ceil(plan.cache_bytes / 1048576))]] : []),
    ["Requested", `${plan.requested.context ?? "auto"} tokens · slots ${plan.requested.slots ?? "auto"} · draft ${plan.requested.spec ?? "auto"} · vision ${plan.requested.vision}`
      + (plan.requested.kv ? ` · KV ${plan.requested.kv}` : "")
      + (plan.requested.dense_prefill ? ` · Prompt gate/up ${plan.requested.dense_prefill}` : "")
      + (plan.requested.dense_draft ? ` · Draft source ${plan.requested.dense_draft}` : "")
      + (plan.requested.atx_activations ? ` · ATX activations ${plan.requested.atx_activations}` : "")],
    ["Planned", execution(plan)], ["Host budget", mib(plan.host_mib)],
    ...(plan.context_limit ? [["Model limit", `${plan.context_limit.toLocaleString()} tokens`]] : []),
    ...(plan.gpu_layers != null ? [["GPU layers", `${plan.gpu_layers} / ${plan.geometry.block_count + 1}`]] : []),
    ...plan.devices.map(d => [d.name, `${mib(d.load_mib)}${d.free_mib ? ` / ${mib(d.free_mib)} free` : ""}`]),
    ["Placement", plan.placement || plan.gpu_mode || "CPU"], ["Features", plan.features.join(", ")]];
  $("facts").replaceChildren(...rows.flatMap(([label, value]) => {
    const dt = document.createElement("dt"), dd = document.createElement("dd");
    dt.textContent = label; dd.textContent = value; return [dt, dd];
  }));
  const warnings = [...plan.warnings];
  if (!plan.devices.length) warnings.push("CPU execution: no weights run on a GPU.");
  else if (plan.gpu_layers <= plan.geometry?.block_count) warnings.push("CPU layers can limit decode speed. Check available GPU memory and context size.");
  if (plan.flags?.includes("--kv-resident") && Number(plan.flags[plan.flags.indexOf("--kv-resident") + 1]) > 0)
    warnings.push("KV streaming uses host memory and transfers attention data over PCIe.");
  $("warnings").textContent = warnings.join("\n");
  $("json").textContent = JSON.stringify(plan, null, 2);
}
function modelButtons() {
  const busy = offline || pendingModelAction || !current || current.changing || !!current.active;
  $("plan").disabled = busy || !current.items.length;
  $("load").disabled = busy || !current.plan || current.state === "ready";
  $("unload").disabled = busy || !current.plan || current.state === "registered";
  $("switch").disabled = busy || !checked;
  $("send").disabled = busy || !current.plan;
}
function update(s) {
  if (!current) {
    options(picker.elements.backend, s.backends); options(picker.elements.scenario, s.scenarios);
    for (const [key, value] of Object.entries(s.defaults)) picker.elements[key].value = value ?? "";
    $("hub").hidden = !s.downloads;
    s.examples.forEach((row, i) => $("examples").add(new Option(row.artifact + " · " + row.repo, i)));
    if (s.plan) details(s.plan, "Registered model");
  }
  current = s;
  const list = JSON.stringify(s.items);
  if (list !== previousItems) {
    const sel = picker.elements.namedItem("id"), id = sel.value;
    sel.replaceChildren(...s.items.map(item => new Option(item.name, item.id)));
    if (id) sel.value = id;
    previousItems = list;
  }
  $("empty").hidden = !!s.items.length;
  if (s.state === "error" && s.error) showError(s.error);
  $("state").textContent = s.state + (s.generated ? " · generated" : "");
  $("state").dataset.s = s.state;
  const p = s.plan;
  $("active").textContent = p ? `${p.alias} · ${p.backend} · ${p.context.toLocaleString()} tokens · ${s.active} active` : "No registered model";
  $("native").hidden = p?.backend !== "basalt";
  $("try").hidden = !p;
  $("loadedFacts").hidden = !s.actual_at_load;
  $("loadedFacts").textContent = s.actual_at_load ? `At load: ${execution(s.actual_at_load)}` : "";
  modelButtons();
  $("endpoint").textContent = p ? `${location.origin}/v1/${p.features.includes("chat") ? "chat/" : ""}completions` : "";
  const t = s.transfer;
  $("cancel").hidden = t.status !== "downloading";
  $("download").disabled = !download?.artifact || t.status === "downloading";
  $("transfer").textContent = t.error?.message || (t.status === "downloading" ? `${Math.floor(100 * t.bytes / t.size)}% · ${t.bytes.toLocaleString()} / ${t.size.toLocaleString()} bytes` : t.status || "");
  if (lastTransfer === "downloading" && t.status === "complete") {
    picker.elements.namedItem("id").value = t.id; checked = null;
  }
  lastTransfer = t.status;
}
async function refresh() {
  const id = ++refreshId;
  try {
    const status = await library("status");
    if (id !== refreshId) return;
    if (offline) showError("");
    offline = false;
    update(status);
  } catch (err) {
    if (id !== refreshId) return;
    offline = true;
    $("state").textContent = "Offline";
    showError(err.message);
    modelButtons();
  }
}
picker.oninput = () => { checked = null; $("switch").disabled = true; };
act("picker", async () => {
  const input = config(); checked = null;
  const result = await library("plan", input);
  if (JSON.stringify(input) === JSON.stringify(config())) { checked = result; details(checked, "Preflight · not loaded"); }
});
act("switch", async () => {
  const plan = await library("select", {...config(), artifact_id: checked.artifact_id});
  checked = null; clearAnswer(); details(plan, "Registered model");
});
for (const action of ["load", "unload"]) act(action, () => api(`/v1/${action}`, {model: current.plan.alias}));
remote.oninput = () => { download = null; $("download").disabled = true; $("files").textContent = ""; };
$("examples").onchange = () => {
  const example = current.examples[$("examples").value];
  if (example) for (const [key, value] of Object.entries(example)) remote.elements[key].value = value;
};
act("remote", async () => {
  const input = fields(remote), info = await library("describe", input);
  if (JSON.stringify(input) !== JSON.stringify(fields(remote))) return;
  download = info;
  remote.elements.revision.value = info.sha;
  $("choices").replaceChildren(...info.choices.map(n => new Option(n, n)));
  $("files").textContent = [`${info.license} · ${info.sha}`, info.artifact ? `${info.size.toLocaleString()} bytes · ${info.backend}` : "Choose an artifact and check again:",
    ...(info.artifact ? info.files.map(f => `${f.name} · ${f.size.toLocaleString()} bytes`) : info.choices), ...info.warnings].join("\n");
});
act("download", async () => {
  await library("download", {repo: download.repo, sha: download.sha, artifact: download.artifact});
  lastTransfer = "downloading";
});
act("cancel", () => library("cancel", {}));
function clearAnswer() {
  $("answer").textContent = $("reasoning").textContent = $("usage").textContent = "";
  $("thinking").hidden = true;
  $("thinking").open = false;
}
$("stop").onclick = () => controller?.abort();
act("generate", async () => {
  controller = new AbortController(); $("stop").hidden = false;
  clearAnswer();
  const p = current.plan, prompt = fields($("generate")).prompt, chat = p.features.includes("chat");
  const body = {model:p.alias, temperature:0, max_tokens:96, stream:true, stream_options:{include_usage:true},
    ...(chat ? {messages:[{role:"user", content:prompt}]} : {prompt})};
  try {
    const r = await api(chat ? "/v1/chat/completions" : "/v1/completions", body, controller.signal);
    const reader = r.body.pipeThrough(new TextDecoderStream()).getReader();
    let pending = "";
    while (true) {
      const {done, value} = await reader.read();
      if (done) throw Error("Incomplete SSE response");
      const lines = (pending + value).split("\n"); pending = lines.pop();
      for (const line of lines) {
        if (!line.startsWith("data:")) continue;
        const data = line.slice(5).trim();
        if (data === "[DONE]") return;
        const chunk = JSON.parse(data), choice = chunk.choices?.[0];
        if (chunk.error) throw Error(chunk.error.message);
        if (choice?.delta?.reasoning_content) {
          $("thinking").hidden = false;
          $("reasoning").textContent += choice.delta.reasoning_content;
        }
        $("answer").textContent += choice?.delta?.content ?? choice?.text ?? "";
        if (chunk.usage) $("usage").textContent = `${chunk.usage.prompt_tokens} input · ${chunk.usage.completion_tokens} output tokens`;
      }
    }
  } finally {
    if (controller.signal.aborted) $("usage").textContent = "Cancelled";
    controller = null;
    $("stop").hidden = true;
  }
});
modelButtons();
refresh(); setInterval(refresh, 2000);
