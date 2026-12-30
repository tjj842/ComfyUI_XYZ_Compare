import { app } from "../../scripts/app.js";

const SWEEP_TYPE = "XYParameterSweep";
const GRID_TYPE = "XYImageGrid";

// X/Y 轴可选的参数（与后端 PARAMETERS 保持一致）。
const AXIS_OPTIONS = [
  { value: "seed", label: "Seed 种子" },
  { value: "steps", label: "Steps 步数" },
  { value: "cfg", label: "CFG" },
  { value: "sampler_name", label: "Sampler 采样器" },
  { value: "scheduler", label: "Scheduler 调度器" },
  { value: "lora_name", label: "LoRA（多模型对比）" },
  { value: "lora_strength_model", label: "LoRA 模型强度" },
  { value: "positive", label: "提示词（正向）" },
  { value: "negative", label: "提示词（负向）" },
];

const AXIS_EDITOR_HINT = {
  seed: "固定种子列表，或每次运行随机 N 个种子。",
  steps: "用下限、上限、步进生成步数列表。",
  cfg: "用下限、上限、步进生成 CFG 列表。",
  sampler_name: "勾选要对比的采样器（勾选顺序就是排列顺序）。",
  scheduler: "勾选要对比的调度器（勾选顺序就是排列顺序）。",
  lora_name: "勾选要对比的 LoRA（None 是不加载的对照基线）。",
  lora_strength_model: "用下限、上限、步进生成强度列表。",
  positive: "每行一条正向提示词，构成提示词矩阵的一列/一行。",
  negative: "每行一条负向提示词，构成提示词矩阵的一列/一行。",
};

// 固定参数里可能被某条轴“占用”而需要禁用的控件（DOM 字段）。
const FIXED_DOM_FIELDS = [
  "seed",
  "steps",
  "cfg",
  "denoise",
  "sampler_name",
  "scheduler",
  "lora_pick",
  "lora_strength_model",
  "lora_strength_clip",
];

const LORA_NONE_TOKENS = /^(none|null|无|不加载|不使用|baseline|基线)$/i;
const MIN_WIDTH = 470;

let activeOverlayClose = null;
let stylesInjected = false;

// ---------------------------------------------------------------------------
// 基础工具
// ---------------------------------------------------------------------------
function isSweep(node) {
  return node?.type === SWEEP_TYPE || node?.comfyClass === SWEEP_TYPE;
}
function isGrid(node) {
  return node?.type === GRID_TYPE || node?.comfyClass === GRID_TYPE;
}
function isChinese() {
  return (navigator.language || "").toLowerCase().startsWith("zh");
}
function getWidget(node, name) {
  return node?.widgets?.find((w) => w.name === name);
}

function setValue(node, name, value, opts = {}) {
  const widget = getWidget(node, name);
  if (!widget) return;
  const notify = opts.notify !== false;
  const changed = widget.value !== value;
  const prev = widget.__prev;
  widget.value = value;
  if (notify && changed) {
    widget.callback?.(value, app.canvas, node);
    node?.onWidgetChanged?.(name, value, prev, widget);
  }
  if (changed && node?.graph) node.graph._version = (node.graph._version || 0) + 1;
  node?.setDirtyCanvas?.(true, true);
  app.graph?.setDirtyCanvas?.(true, true);
}

function splitValues(text) {
  return String(text ?? "")
    .split(/[,;\r\n]+/)
    .map((s) => s.trim())
    .filter(Boolean);
}

function getLoraNames(node) {
  const widget = getWidget(node, "lora_name");
  const raw = widget?.options?.values;
  const values = typeof raw === "function" ? raw() : raw;
  if (!Array.isArray(values)) return [];
  return values.filter((v) => v && v !== "None");
}

function resolveLoraToken(token, names) {
  const text = String(token ?? "").trim();
  if (!text) return null;
  if (LORA_NONE_TOKENS.test(text)) return "None";
  const lower = text.toLowerCase();
  const exact = names.find((n) => n.toLowerCase() === lower);
  if (exact) return exact;
  const baseMatches = names.filter((n) => {
    const base = n.split(/[\\/]/).pop() || n;
    const stem = base.replace(/\.[^.]+$/, "");
    return base.toLowerCase() === lower || stem.toLowerCase() === lower;
  });
  if (baseMatches.length === 1) return baseMatches[0];
  const pathMatches = names.filter((n) => n.replace(/\.[^.]+$/, "").toLowerCase() === lower);
  if (pathMatches.length === 1) return pathMatches[0];
  const partial = names.filter((n) => n.toLowerCase().includes(lower));
  if (partial.length === 1) return partial[0];
  return null;
}

function parseLoraSelection(node, text) {
  const raw = String(text ?? "").trim();
  if (!raw) return [];
  const names = getLoraNames(node);
  const resolved = [];
  const add = (name) => {
    if (!name || resolved.includes(name)) return;
    resolved.push(name);
  };
  const resolveLine = (line) => {
    const trimmed = line.trim();
    if (!trimmed) return;
    const whole = resolveLoraToken(trimmed, names);
    if (whole) {
      add(whole);
      return;
    }
    for (const sep of [";", ","]) {
      if (!trimmed.includes(sep)) continue;
      const tokens = trimmed.split(sep).map((t) => t.trim()).filter(Boolean);
      if (tokens.length <= 1) continue;
      const found = tokens.map((t) => resolveLoraToken(t, names));
      if (found.every(Boolean)) {
        found.forEach(add);
        return;
      }
    }
  };
  const lines = raw.split(/[\r\n]+/).filter((l) => l.trim());
  if (lines.length > 1) lines.forEach(resolveLine);
  else resolveLine(raw);
  return resolved;
}

function parsePromptSelection(text) {
  return String(text ?? "")
    .split(/\r?\n/)
    .map((s) => s.trim())
    .filter(Boolean);
}

function describeAxis(node, axis) {
  const param = getWidget(node, `${axis}_parameter`)?.value ?? "";
  const raw = String(getWidget(node, `${axis}_values`)?.value ?? "");
  let items = [];
  let summary = "";
  if (param === "lora_name") {
    items = parseLoraSelection(node, raw);
    summary = items.length ? `已选 ${items.length} 项` : "未选择";
  } else if (param === "positive" || param === "negative") {
    items = parsePromptSelection(raw);
    summary = items.length ? `${items.length} 条提示词` : "未填写";
  } else if (param === "seed") {
    items = splitValues(raw);
    const isRandom = items.length === 1 && /^(random|rand|随机)\s*[:：=×xX*(（]?\s*\d+/i.test(items[0]);
    summary = isRandom ? "每次运行随机种子" : items.length ? `${items.length} 个种子` : "未填写";
  } else {
    items = splitValues(raw);
    summary = items.length ? `${items.length} 项` : "未填写";
  }
  return { param, raw, items, summary };
}

function fmtNum(value) {
  const n = Number(value);
  if (!Number.isFinite(n)) return String(value);
  if (Number.isInteger(n)) return String(n);
  return String(parseFloat(n.toFixed(6)));
}

// ---------------------------------------------------------------------------
// 样式注入
// ---------------------------------------------------------------------------
function injectStyles() {
  if (stylesInjected || document.getElementById("xyz-style")) return;
  const style = document.createElement("style");
  style.id = "xyz-style";
  style.textContent = `
  .xyz-root, .xyz-root * { box-sizing: border-box; }
  .xyz-root {
    width: 100%;
    padding: 9px 10px 10px;
    background: #16181d;
    color: #e7ebf0;
    font-family: system-ui, -apple-system, "Segoe UI", "Microsoft YaHei", sans-serif;
    font-size: 11.5px;
    line-height: 1.4;
    border-radius: 0 0 6px 6px;
    pointer-events: none;
  }
  .xyz-root input, .xyz-root select, .xyz-root textarea, .xyz-root button,
  .xyz-root label, .xyz-root .xyz-chip { pointer-events: auto; }

  .xyz-sec { background: #1d2128; border: 1px solid #2b303a; border-radius: 7px; padding: 7px 8px; margin-bottom: 7px; }
  .xyz-sec:last-child { margin-bottom: 0; }
  .xyz-sec-head {
    display: flex; align-items: center; justify-content: space-between; gap: 8px;
    margin-bottom: 6px; font-weight: 700; font-size: 10px; letter-spacing: 0.5px;
    color: #9eb0c8; text-transform: uppercase;
  }
  .xyz-sec-head .xyz-hint { font-weight: 500; text-transform: none; color: #6b7482; font-size: 10px; }

  .xyz-label { display: flex; align-items: center; justify-content: space-between; gap: 8px; margin-bottom: 2px; color: #9aa4b2; font-size: 10px; }
  .xyz-lora-pick {
    width: 100%; display: flex; align-items: center; gap: 8px; text-align: left; font-family: inherit;
    background: #12151a; border: 1px solid #343b47; border-radius: 5px; color: #e7ebf0;
    padding: 5px 8px; font-size: 11px; line-height: 1.4; cursor: pointer;
  }
  .xyz-lora-pick:hover:not(:disabled) { border-color: #d8a62a; }
  .xyz-lora-pick:disabled { opacity: 0.55; cursor: not-allowed; }
  .xyz-lora-pick .xyz-lora-current { flex: 1; min-width: 0; overflow: hidden; text-overflow: ellipsis; white-space: nowrap; }
  .xyz-lora-pick .xyz-lora-current.none { color: #ffdc64; }
  .xyz-lora-pick .xyz-lora-action { flex: none; color: #9aa4b2; font-size: 10px; white-space: nowrap; }

  .xyz-input, .xyz-select, .xyz-textarea {
    width: 100%; background: #12151a; border: 1px solid #343b47; border-radius: 5px;
    color: #e7ebf0; padding: 4px 6px; font-size: 11px; font-family: inherit;
  }
  .xyz-input:focus, .xyz-select:focus, .xyz-textarea:focus { border-color: #d8a62a; outline: none; }
  .xyz-textarea { resize: vertical; min-height: 28px; line-height: 1.4; }
  .xyz-input:disabled, .xyz-select:disabled, .xyz-textarea:disabled { opacity: 0.45; cursor: not-allowed; }

  .xyz-axis { border: 1px solid #2e3540; border-radius: 6px; margin-bottom: 6px; background: #1a1e24; overflow: hidden; }
  .xyz-axis:last-child { margin-bottom: 0; }
  .xyz-axis-head { display: flex; align-items: center; gap: 7px; padding: 4px 6px; background: #1f242b; border-bottom: 1px solid #2e3540; }
  .xyz-badge { flex: none; width: 20px; height: 20px; border-radius: 5px; display: inline-flex; align-items: center; justify-content: center; font-weight: 800; font-size: 11px; color: #17191e; }
  .xyz-badge.x { background: #ffd166; }
  .xyz-badge.y { background: #7cc4f8; }
  .xyz-axis-head .xyz-select { flex: 1; padding: 4px 6px; font-size: 11px; }
  .xyz-edit { flex: none; border: 1px solid #3a4351; background: #2a313c; color: #e7ebf0; border-radius: 5px; padding: 4px 8px; font-size: 11px; cursor: pointer; }
  .xyz-edit:hover { background: #37414f; }
  .xyz-axis-body { padding: 5px 6px 6px; }
  .xyz-axis-body .xyz-textarea { min-height: 26px; margin-bottom: 4px; }

  .xyz-summary { display: flex; flex-wrap: wrap; gap: 3px; color: #b7c0cc; font-size: 10px; }
  .xyz-chip { background: #242a33; border: 1px solid #333b47; border-radius: 4px; padding: 1px 5px; max-width: 150px; overflow: hidden; text-overflow: ellipsis; white-space: nowrap; color: #e7ebf0; }
  .xyz-chip.more { color: #9aa4b2; border-style: dashed; }

  .xyz-grid { display: grid; grid-template-columns: 1fr 1fr; gap: 5px; }
  .xyz-grid .xyz-field { margin-bottom: 0; }
  .xyz-grid .xyz-field.span2 { grid-column: 1 / -1; }

  .xyz-status { margin-top: 7px; padding: 6px 8px; border-radius: 6px; background: #1b1f25; border: 1px solid #2a3039; color: #aab3bf; font-size: 10.5px; display: flex; align-items: center; gap: 8px; justify-content: space-between; }
  .xyz-status .xyz-count { color: #ffd166; font-weight: 700; white-space: nowrap; }
  .xyz-status .xyz-note { color: #6b7482; text-align: right; }

  /* 弹窗 */
  .xyz-overlay { position: fixed; inset: 0; z-index: 100000; background: rgba(0,0,0,0.64); display: flex; align-items: center; justify-content: center; font-family: system-ui, -apple-system, "Segoe UI", "Microsoft YaHei", sans-serif; }
  .xyz-modal { width: min(700px, calc(100vw - 32px)); max-height: min(760px, calc(100vh - 48px)); background: #1c1f26; color: #e7ebf0; border: 1px solid #3b414d; border-radius: 10px; box-shadow: 0 18px 60px rgba(0,0,0,0.6); display: flex; flex-direction: column; overflow: hidden; }
  .xyz-modal-head { padding: 15px 18px 8px; display: flex; gap: 12px; align-items: flex-start; }
  .xyz-modal-title { flex: 1; font-size: 16px; font-weight: 700; line-height: 1.3; min-width: 0; }
  .xyz-modal-sub { margin-top: 3px; font-size: 12px; color: #9aa4b2; line-height: 1.5; }
  .xyz-close { flex: none; width: 28px; height: 28px; border: 1px solid #3c4350; border-radius: 6px; background: #262b34; color: #d6dce5; font-size: 16px; line-height: 1; cursor: pointer; }
  .xyz-close:hover { background: #343b47; }
  .xyz-modal-body { flex: 1; min-height: 0; overflow-y: auto; padding: 4px 18px 12px; }
  .xyz-search { width: 100%; height: 34px; padding: 0 11px; margin-bottom: 8px; border: 1px solid #3b4250; border-radius: 6px; background: #111419; color: #e7ebf0; font-size: 13px; }
  .xyz-search:focus { border-color: #d8a62a; outline: none; }
  .xyz-row { display: flex; align-items: center; gap: 10px; padding: 6px 8px; border-radius: 5px; cursor: pointer; font-size: 13px; line-height: 1.4; }
  .xyz-row:hover { background: #2b313b; }
  .xyz-row input[type="checkbox"] { flex: none; width: 15px; height: 15px; margin: 0; accent-color: #d8a62a; cursor: pointer; }
  .xyz-row .xyz-name { flex: 1; min-width: 0; overflow: hidden; text-overflow: ellipsis; white-space: nowrap; }
  .xyz-row.baseline { border-bottom: 1px solid #2b303a; color: #ffdc64; font-weight: 600; }

  .xyz-formgrid { display: grid; grid-template-columns: 1fr 1fr 1fr; gap: 8px; }
  .xyz-minilabel { color: #9aa4b2; font-size: 11px; }
  .xyz-miniinput { width: 100%; background: #12151a; border: 1px solid #343b47; border-radius: 5px; color: #e7ebf0; padding: 6px 8px; font-size: 13px; font-family: inherit; }
  .xyz-miniinput:focus { border-color: #d8a62a; outline: none; }
  .xyz-preview { color: #9aa4b2; font-size: 11.5px; line-height: 1.5; }
  .xyz-prompt-row { display: flex; gap: 6px; align-items: flex-start; margin-bottom: 6px; }
  .xyz-prompt-row textarea { flex: 1; min-height: 44px; background: #12151a; border: 1px solid #343b47; border-radius: 5px; color: #e7ebf0; padding: 6px 8px; font-size: 12.5px; resize: vertical; font-family: inherit; }
  .xyz-prompt-row textarea:focus { border-color: #d8a62a; outline: none; }
  .xyz-prompt-row button { flex: none; width: 26px; height: 26px; border: 1px solid #3a4351; background: #2a313c; color: #e7ebf0; border-radius: 5px; cursor: pointer; font-size: 13px; line-height: 1; }
  .xyz-prompt-row button:hover { background: #37414f; }
  .xyz-radio { display: flex; align-items: center; gap: 8px; padding: 7px 9px; border-radius: 5px; cursor: pointer; }
  .xyz-radio:hover { background: #262b34; }
  .xyz-radio input { accent-color: #d8a62a; }

  .xyz-modal-foot { display: flex; align-items: center; justify-content: space-between; gap: 12px; padding: 12px 18px; border-top: 1px solid #2f3540; background: #191c21; flex: none; }
  .xyz-status-text { font-size: 12px; color: #9aa4b2; }
  .xyz-actions { display: flex; align-items: center; gap: 8px; flex: none; }
  .xyz-btn { height: 32px; padding: 0 14px; border: 1px solid #454d5c; border-radius: 6px; background: #2c323d; color: #e7ebf0; font-size: 13px; cursor: pointer; }
  .xyz-btn:hover { background: #39414f; }
  .xyz-btn:disabled { opacity: 0.45; cursor: not-allowed; }
  .xyz-btn.primary { border-color: #d8a62a; background: #d8a62a; color: #181a1e; font-weight: 700; }
  .xyz-btn.primary:hover { background: #e6b640; }
  `;
  document.head.appendChild(style);
  stylesInjected = true;
}

function showOverlay(panel) {
  injectStyles();
  if (activeOverlayClose) activeOverlayClose();
  const overlay = document.createElement("div");
  overlay.className = "xyz-overlay";
  overlay.appendChild(panel);
  document.body.appendChild(overlay);
  let closed = false;
  function dismiss() {
    if (closed) return;
    closed = true;
    window.removeEventListener("keydown", onKey, true);
    overlay.remove();
    if (activeOverlayClose === dismiss) activeOverlayClose = null;
  }
  activeOverlayClose = dismiss;
  const onKey = (event) => {
    if (event.key === "Escape") {
      event.preventDefault();
      event.stopPropagation();
      dismiss();
    }
  };
  window.addEventListener("keydown", onKey, true);
  overlay.addEventListener("mousedown", (event) => {
    if (event.target === overlay) dismiss();
  });
  return { overlay, dismiss };
}

function makeHead(node, axis, param, title) {
  const head = document.createElement("div");
  head.className = "xyz-modal-head";
  const wrap = document.createElement("div");
  wrap.style.cssText = "flex:1;min-width:0;";
  const t = document.createElement("div");
  t.className = "xyz-modal-title";
  const axisLabel = axis === "y" ? "Y" : "X";
  t.textContent = title || (isChinese() ? `${axisLabel} 轴` : `${axisLabel} axis`);
  const sub = document.createElement("div");
  sub.className = "xyz-modal-sub";
  sub.textContent = AXIS_EDITOR_HINT[param] ?? "";
  wrap.append(t, sub);
  const close = document.createElement("button");
  close.type = "button";
  close.className = "xyz-close";
  close.textContent = "×";
  head.append(wrap, close);
  return { head, close };
}

function makeFoot({ onClear, onCancel, onConfirm, confirmText, confirmDisabled }) {
  const foot = document.createElement("div");
  foot.className = "xyz-modal-foot";
  const status = document.createElement("div");
  status.className = "xyz-status-text";
  const actions = document.createElement("div");
  actions.className = "xyz-actions";
  if (onClear) {
    const clear = document.createElement("button");
    clear.type = "button";
    clear.className = "xyz-btn";
    clear.textContent = isChinese() ? "清空" : "Clear";
    clear.addEventListener("click", onClear);
    actions.appendChild(clear);
  }
  const cancel = document.createElement("button");
  cancel.type = "button";
  cancel.className = "xyz-btn";
  cancel.textContent = isChinese() ? "取消" : "Cancel";
  cancel.addEventListener("click", onCancel);
  const confirm = document.createElement("button");
  confirm.type = "button";
  confirm.className = "xyz-btn primary";
  confirm.textContent = confirmText ?? (isChinese() ? "确定" : "OK");
  if (confirmDisabled !== undefined) confirm.disabled = confirmDisabled;
  confirm.addEventListener("click", onConfirm);
  actions.append(cancel, confirm);
  foot.append(status, actions);
  return { foot, status, confirm };
}

function applyAxis(node, axis, param, valuesText) {
  setValue(node, `${axis}_parameter`, param);
  setValue(node, `${axis}_values`, valuesText);
  refreshSweepPanel(node);
}

function resolveCurrentTokens(node, axis, param) {
  const raw = String(getWidget(node, `${axis}_values`)?.value ?? "");
  if (param === "lora_name") return parseLoraSelection(node, raw);
  if (param === "positive" || param === "negative") return parsePromptSelection(raw);
  return splitValues(raw);
}

// ---------------------------------------------------------------------------
// 列表选择弹窗（采样器 / 调度器 / LoRA）
// ---------------------------------------------------------------------------
function openListPicker(node, axis, param) {
  const zh = isChinese();
  const axisLabel = axis === "y" ? "Y" : "X";
  const options =
    param === "lora_name"
      ? ["None", ...getLoraNames(node)]
      : param === "sampler_name"
        ? [...(getWidget(node, "sampler_name")?.options?.values ?? [])]
        : [...(getWidget(node, "scheduler")?.options?.values ?? [])];

  const selected = new Map();
  for (const value of resolveCurrentTokens(node, axis, param)) selected.set(value, true);

  const panel = document.createElement("div");
  panel.className = "xyz-modal";
  const { head, close } = makeHead(
    node,
    axis,
    param,
    zh
      ? `选择 ${param === "lora_name" ? "LoRA" : param === "sampler_name" ? "采样器" : "调度器"}（${axisLabel} 轴）`
      : `Pick ${param} (${axisLabel} axis)`,
  );
  const body = document.createElement("div");
  body.className = "xyz-modal-body";

  const search = document.createElement("input");
  search.className = "xyz-search";
  search.placeholder = zh ? "搜索…" : "Search…";
  body.appendChild(search);

  const list = document.createElement("div");
  const rows = [];
  let visibleCount = options.length;
  for (const value of options) {
    const label = document.createElement("label");
    label.className = "xyz-row" + (param === "lora_name" && value === "None" ? " baseline" : "");
    const box = document.createElement("input");
    box.type = "checkbox";
    box.checked = selected.has(value);
    box.addEventListener("change", () => {
      if (box.checked) selected.set(value, true);
      else selected.delete(value);
      update();
    });
    const name = document.createElement("span");
    name.className = "xyz-name";
    name.textContent = param === "lora_name" && value === "None"
      ? (zh ? "None（不加载 LoRA，作为对照基线）" : "None (no LoRA, baseline)")
      : value;
    name.title = value;
    label.append(box, name);
    list.appendChild(label);
    rows.push({ value, label, box });
  }

  let filterText = "";
  function applyFilter() {
    const q = filterText.trim().toLowerCase();
    visibleCount = 0;
    for (const { value, label } of rows) {
      const show = value === "None" || !q || value.toLowerCase().includes(q);
      label.style.display = show ? "" : "none";
      if (show) visibleCount += 1;
    }
    update();
  }
  search.addEventListener("input", () => {
    filterText = search.value;
    applyFilter();
  });

  function update() {
    foot.status.textContent = zh
      ? `已选 ${selected.size} 项 · 显示 ${visibleCount} / ${options.length}`
      : `${selected.size} selected · ${visibleCount} / ${options.length} shown`;
    foot.confirm.disabled = selected.size === 0;
    foot.confirm.textContent = zh ? `确定（${selected.size}）` : `OK (${selected.size})`;
  }

  function cancel() {
    over.dismiss();
    if (param === "lora_name") {
      const raw = String(getWidget(node, `${axis}_values`)?.value ?? "");
      if (!parseLoraSelection(node, raw).length) {
        setValue(node, `${axis}_values`, "None");
        refreshSweepPanel(node);
      }
    }
  }

  const foot = makeFoot({
    onClear: () => {
      selected.clear();
      for (const { box } of rows) box.checked = false;
      update();
    },
    onCancel: cancel,
    onConfirm: () => {
      const picked = [...selected.keys()];
      over.dismiss();
      applyAxis(node, axis, param, param === "lora_name" ? picked.join("\n") : picked.join(", "));
    },
  });
  close.addEventListener("click", cancel);

  body.appendChild(list);
  panel.append(head, body, foot.foot);
  const over = showOverlay(panel);
  update();
  requestAnimationFrame(() => search.focus());
}

// ---------------------------------------------------------------------------
// 固定参数 LoRA 单选弹窗（带关键字搜索）
// ---------------------------------------------------------------------------
function openLoraPicker(node) {
  const zh = isChinese();
  const current = getWidget(node, "lora_name")?.value ?? "None";
  const options = ["None", ...getLoraNames(node)];
  let pending = options.includes(current) ? current : "None";

  const labelOf = (value) =>
    value === "None"
      ? (zh ? "None（不加载 LoRA）" : "None (no LoRA)")
      : value;

  const panel = document.createElement("div");
  panel.className = "xyz-modal";

  const head = document.createElement("div");
  head.className = "xyz-modal-head";
  const headWrap = document.createElement("div");
  headWrap.style.cssText = "flex:1;min-width:0;";
  const title = document.createElement("div");
  title.className = "xyz-modal-title";
  title.textContent = zh ? "选择 LoRA" : "Pick LoRA";
  const sub = document.createElement("div");
  sub.className = "xyz-modal-sub";
  sub.textContent = zh
    ? "输入关键字搜索，点击选择一个要应用的 LoRA；None 表示不加载。双击可直接选中。"
    : "Search and click a LoRA to apply it; None means no LoRA. Double-click to pick directly.";
  headWrap.append(title, sub);
  const close = document.createElement("button");
  close.type = "button";
  close.className = "xyz-close";
  close.textContent = "×";
  head.append(headWrap, close);

  const body = document.createElement("div");
  body.className = "xyz-modal-body";

  const search = document.createElement("input");
  search.className = "xyz-search";
  search.type = "search";
  search.placeholder = zh ? "搜索 LoRA（名称 / 路径关键字）…" : "Search LoRA (name / path)…";
  search.autocomplete = "off";
  body.appendChild(search);

  const list = document.createElement("div");
  const rows = [];
  let visibleCount = options.length;

  for (const value of options) {
    const label = document.createElement("label");
    label.className = "xyz-row" + (value === "None" ? " baseline" : "");
    const radio = document.createElement("input");
    radio.type = "radio";
    radio.name = "xyz-fixed-lora";
    radio.checked = value === pending;
    radio.addEventListener("change", () => {
      pending = value;
      update();
    });
    const name = document.createElement("span");
    name.className = "xyz-name";
    name.textContent = value === "None" && zh
      ? "None（不加载 LoRA）"
      : value === "None"
        ? "None (no LoRA)"
        : value;
    name.title = value;
    label.append(radio, name);
    label.addEventListener("dblclick", () => {
      pending = value;
      radio.checked = true;
      confirm();
    });
    list.appendChild(label);
    rows.push({ value, label, radio });
  }

  function applyFilter() {
    const q = search.value.trim().toLowerCase();
    visibleCount = 0;
    for (const { value, label } of rows) {
      const show = value === "None" || !q || value.toLowerCase().includes(q);
      label.style.display = show ? "" : "none";
      if (show) visibleCount += 1;
    }
    update();
  }
  search.addEventListener("input", applyFilter);

  const foot = makeFoot({
    onCancel: () => over.dismiss(),
    onConfirm: () => confirm(),
  });

  function update() {
    for (const { value, radio } of rows) radio.checked = value === pending;
    foot.status.textContent = zh
      ? `显示 ${visibleCount} / ${options.length} · 当前：${labelOf(pending)}`
      : `${visibleCount} / ${options.length} shown · current: ${labelOf(pending)}`;
    foot.status.style.cssText = "min-width:0;overflow:hidden;text-overflow:ellipsis;white-space:nowrap;";
    foot.status.title = labelOf(pending);
    foot.confirm.disabled = false;
  }

  function confirm() {
    over.dismiss();
    setValue(node, "lora_name", pending);
    refreshSweepPanel(node);
  }

  close.addEventListener("click", () => over.dismiss());
  search.addEventListener("keydown", (event) => {
    if (event.key !== "Enter") return;
    event.preventDefault();
    const q = search.value.trim().toLowerCase();
    let target = null;
    if (q) {
      const matched = rows.find((r) => r.value !== "None" && r.value.toLowerCase().includes(q));
      target = matched ?? rows.find((r) => r.value === pending);
    } else {
      target = rows.find((r) => r.value === pending);
    }
    if (target) {
      pending = target.value;
      confirm();
    }
  });

  body.appendChild(list);
  panel.append(head, body, foot.foot);
  const over = showOverlay(panel);
  update();
  requestAnimationFrame(() => {
    search.focus();
    rows.find((r) => r.value === pending)?.label.scrollIntoView({ block: "nearest" });
  });
}

// ---------------------------------------------------------------------------
// 提示词矩阵编辑器
// ---------------------------------------------------------------------------
function openPromptEditor(node, axis, param) {
  const zh = isChinese();
  const axisLabel = axis === "y" ? "Y" : "X";
  const fixedPrompt = String(getWidget(node, param)?.value ?? "");
  const prompts = parsePromptSelection(getWidget(node, `${axis}_values`)?.value);
  if (!prompts.length) prompts.push("");

  const panel = document.createElement("div");
  panel.className = "xyz-modal";
  const { head, close } = makeHead(
    node,
    axis,
    param,
    zh
      ? `${param === "positive" ? "正向" : "负向"}提示词矩阵（${axisLabel} 轴）`
      : `${param} prompt matrix (${axisLabel} axis)`,
  );
  const body = document.createElement("div");
  body.className = "xyz-modal-body";

  const toolbar = document.createElement("div");
  toolbar.style.cssText = "display:flex;gap:8px;margin-bottom:10px;";
  const addBtn = document.createElement("button");
  addBtn.type = "button";
  addBtn.className = "xyz-btn";
  addBtn.textContent = zh ? "+ 添加一行" : "+ Add row";
  const copyBtn = document.createElement("button");
  copyBtn.type = "button";
  copyBtn.className = "xyz-btn";
  copyBtn.textContent = zh ? "从固定提示词复制" : "Copy from prompt";
  copyBtn.disabled = !fixedPrompt.trim();
  toolbar.append(addBtn, copyBtn);
  body.appendChild(toolbar);

  const list = document.createElement("div");
  body.appendChild(list);

  function render() {
    list.replaceChildren();
    prompts.forEach((text, index) => {
      const row = document.createElement("div");
      row.className = "xyz-prompt-row";
      const ta = document.createElement("textarea");
      ta.value = text;
      ta.placeholder = zh ? `第 ${index + 1} 条提示词…` : `Prompt ${index + 1}…`;
      ta.addEventListener("input", () => {
        prompts[index] = ta.value;
      });
      const up = document.createElement("button");
      up.textContent = "↑";
      up.addEventListener("click", () => {
        if (index === 0) return;
        [prompts[index - 1], prompts[index]] = [prompts[index], prompts[index - 1]];
        render();
      });
      const down = document.createElement("button");
      down.textContent = "↓";
      down.addEventListener("click", () => {
        if (index === prompts.length - 1) return;
        [prompts[index + 1], prompts[index]] = [prompts[index], prompts[index + 1]];
        render();
      });
      const del = document.createElement("button");
      del.textContent = "×";
      del.addEventListener("click", () => {
        prompts.splice(index, 1);
        if (!prompts.length) prompts.push("");
        render();
      });
      row.append(ta, up, down, del);
      list.appendChild(row);
    });
    const info = document.createElement("div");
    info.className = "xyz-preview";
    info.textContent = zh
      ? `共 ${prompts.filter((p) => p.trim()).length} 条有效提示词 · 每行一条，逗号不会被拆分`
      : `${prompts.filter((p) => p.trim()).length} prompt(s) · one per line`;
    list.appendChild(info);
  }

  addBtn.addEventListener("click", () => {
    prompts.push("");
    render();
    const tabs = list.querySelectorAll("textarea");
    tabs[tabs.length - 1]?.focus();
  });
  copyBtn.addEventListener("click", () => {
    prompts.push(fixedPrompt.trim());
    render();
  });

  render();

  const foot = makeFoot({
    onClear: () => {
      prompts.length = 0;
      prompts.push("");
      render();
    },
    onCancel: () => over.dismiss(),
    onConfirm: () => {
      const values = [...list.querySelectorAll("textarea")]
        .map((ta) => ta.value.replace(/\s*\n+\s*/g, " ").trim())
        .filter(Boolean);
      over.dismiss();
      applyAxis(node, axis, param, values.join("\n"));
    },
  });
  close.addEventListener("click", () => over.dismiss());
  panel.append(head, body, foot.foot);
  const over = showOverlay(panel);
}

// ---------------------------------------------------------------------------
// 数值范围生成器（steps / cfg / lora_strength_model）
// ---------------------------------------------------------------------------
function openRangeEditor(node, axis, param) {
  const zh = isChinese();
  const axisLabel = axis === "y" ? "Y" : "X";
  const intOnly = param === "steps";
  const current = splitValues(getWidget(node, `${axis}_values`)?.value)
    .map((v) => Number(v))
    .filter((n) => Number.isFinite(n));
  const defaults =
    param === "lora_strength_model"
      ? [0, 1, 0.2]
      : param === "cfg"
        ? [2, 8, 2]
        : [10, 30, 5];
  const minVal = current.length ? current[0] : defaults[0];
  const maxVal = current.length > 1 ? current[current.length - 1] : defaults[1];
  const stepVal = current.length > 2 ? current[1] - current[0] : defaults[2];

  const titleMap = {
    steps: zh ? "步数范围（Steps）" : "Steps range",
    cfg: zh ? "CFG 范围" : "CFG range",
    lora_strength_model: zh ? "LoRA 模型强度范围" : "LoRA model strength range",
  };
  const panel = document.createElement("div");
  panel.className = "xyz-modal";
  const { head, close } = makeHead(node, axis, param, `${titleMap[param]}（${axisLabel} 轴）`);
  const body = document.createElement("div");
  body.className = "xyz-modal-body";

  const grid = document.createElement("div");
  grid.className = "xyz-formgrid";
  if (param === "lora_strength_model") {
    const picked = getWidget(node, "lora_name")?.value ?? "None";
    const note = document.createElement("div");
    note.className = "xyz-preview";
    note.style.cssText = "margin-bottom:8px;";
    note.textContent =
      picked === "None"
        ? (zh ? "⚠ 当前节点下方 LoRA 为 None；请先选择要对比的 LoRA，否则强度对比不会有效果。" : "⚠ LoRA is None; choose the LoRA to compare first.")
        : (zh ? `当前要对比的 LoRA：${picked}` : `LoRA being compared: ${picked}`);
    body.appendChild(note);
  }
  const mkField = (label, val, step) => {
    const f = document.createElement("label");
    f.className = "xyz-minilabel";
    f.style.display = "flex";
    f.style.flexDirection = "column";
    f.style.gap = "3px";
    const span = document.createElement("span");
    span.textContent = label;
    const input = document.createElement("input");
    input.type = "number";
    input.className = "xyz-miniinput";
    input.step = String(step ?? "any");
    input.value = String(val);
    f.append(span, input);
    grid.appendChild(f);
    return input;
  };
  const minInput = mkField(zh ? "下限" : "Min", minVal, intOnly ? 1 : 0.1);
  const maxInput = mkField(zh ? "上限" : "Max", maxVal, intOnly ? 1 : 0.1);
  const stepInput = mkField(zh ? "步进" : "Step", stepVal, intOnly ? 1 : 0.1);
  body.appendChild(grid);

  const preview = document.createElement("div");
  preview.className = "xyz-preview";
  preview.style.cssText = "margin-top:10px;";

  function compute() {
    const min = Number(minInput.value);
    const max = Number(maxInput.value);
    const step = Number(stepInput.value);
    if (![min, max, step].every((n) => Number.isFinite(n))) {
      preview.textContent = zh ? "请输入有效数字。" : "Enter valid numbers.";
      return null;
    }
    if (step <= 0) {
      preview.textContent = zh ? "步进必须大于 0。" : "Step must be > 0.";
      return null;
    }
    if (max < min) {
      preview.textContent = zh ? "上限不能小于下限。" : "Max must be >= min.";
      return null;
    }
    const values = [];
    for (let v = min; v <= max + 1e-9; v += step) {
      values.push(intOnly ? Math.round(v) : Number(v.toFixed(6)));
      if (values.length > 256) break;
    }
    if (values.length > 256) {
      preview.textContent = zh ? "档位超过 256 个，请增大步进。" : "More than 256 steps; increase step.";
      return null;
    }
    if (values.length < 1) {
      preview.textContent = zh ? "没有可生成的档位。" : "No values to generate.";
      return null;
    }
    const shown = values.length > 8 ? [...values.slice(0, 8), "…"] : values;
    preview.textContent = zh
      ? `${values.length} 个档位：${shown.map(fmtNum).join(", ")}`
      : `${values.length} value(s): ${shown.map(fmtNum).join(", ")}`;
    return values;
  }
  [minInput, maxInput, stepInput].forEach((el) => el.addEventListener("input", compute));
  body.appendChild(preview);
  compute();

  const foot = makeFoot({
    onCancel: () => over.dismiss(),
    onConfirm: () => {
      const values = compute();
      if (!values) return;
      over.dismiss();
      applyAxis(node, axis, param, values.map(fmtNum).join(", "));
    },
  });
  close.addEventListener("click", () => over.dismiss());
  panel.append(head, body, foot.foot);
  const over = showOverlay(panel);
}

// ---------------------------------------------------------------------------
// 种子编辑器（固定列表 / 每次运行随机）
// ---------------------------------------------------------------------------
function openSeedEditor(node, axis) {
  const zh = isChinese();
  const axisLabel = axis === "y" ? "Y" : "X";
  const raw = String(getWidget(node, `${axis}_values`)?.value ?? "");
  const tokens = splitValues(raw);
  const randomMatch = raw.trim().match(/^(random|rand|随机)\s*[:：=×xX*(（]?\s*(\d+)\s*\)?$/i);
  const isRandom = Boolean(randomMatch);

  const panel = document.createElement("div");
  panel.className = "xyz-modal";
  const { head, close } = makeHead(node, axis, "seed", `Seed（${axisLabel} 轴）`);
  const body = document.createElement("div");
  body.className = "xyz-modal-body";

  const modeWrap = document.createElement("div");
  const fixedRadio = document.createElement("label");
  fixedRadio.className = "xyz-radio";
  const fixedBox = document.createElement("input");
  fixedBox.type = "radio";
  fixedBox.name = "xyz-seed-mode";
  fixedBox.checked = !isRandom;
  fixedRadio.append(fixedBox, document.createTextNode(zh ? "固定种子列表" : "Fixed seed list"));
  const randomRadio = document.createElement("label");
  randomRadio.className = "xyz-radio";
  const randomBox = document.createElement("input");
  randomBox.type = "radio";
  randomBox.name = "xyz-seed-mode";
  randomBox.checked = isRandom;
  randomRadio.append(randomBox, document.createTextNode(zh ? "每次运行随机 N 个种子" : "Random N seeds each run"));
  modeWrap.append(fixedRadio, randomRadio);
  body.appendChild(modeWrap);

  const fixedPanel = document.createElement("div");
  fixedPanel.style.cssText = "margin-top:8px;";
  const fixedTa = document.createElement("textarea");
  fixedTa.className = "xyz-textarea";
  fixedTa.style.minHeight = "64px";
  fixedTa.value = tokens.join("\n");
  const genRow = document.createElement("div");
  genRow.style.cssText = "display:flex;gap:8px;align-items:center;margin-top:6px;";
  const genCount = document.createElement("input");
  genCount.type = "number";
  genCount.className = "xyz-miniinput";
  genCount.style.width = "80px";
  genCount.min = "1";
  genCount.max = "256";
  genCount.value = "3";
  const genBtn = document.createElement("button");
  genBtn.type = "button";
  genBtn.className = "xyz-btn";
  genBtn.textContent = zh ? "随机生成这些固定种子" : "Generate random fixed seeds";
  genRow.append(genCount, genBtn);
  fixedPanel.append(fixedTa, genRow);
  body.appendChild(fixedPanel);

  const randomPanel = document.createElement("div");
  randomPanel.style.cssText = "margin-top:8px;";
  const randomLabel = document.createElement("label");
  randomLabel.className = "xyz-minilabel";
  randomLabel.textContent = zh ? "每次运行随机种子数量" : "Seed count per run";
  const randomCount = document.createElement("input");
  randomCount.type = "number";
  randomCount.className = "xyz-miniinput";
  randomCount.min = "1";
  randomCount.max = "256";
  randomCount.value = randomMatch ? randomMatch[2] : "3";
  randomLabel.append(randomCount);
  const randomNote = document.createElement("div");
  randomNote.className = "xyz-preview";
  randomNote.style.marginTop = "6px";
  randomNote.textContent = zh
    ? "每次队列运行时由后端重新生成随机种子，网格会显示实际种子值。"
    : "Seeds are regenerated server-side on every queue run; the grid shows the actual values.";
  randomPanel.append(randomLabel, randomNote);
  body.appendChild(randomPanel);

  function syncMode() {
    fixedPanel.style.display = randomBox.checked ? "none" : "";
    randomPanel.style.display = randomBox.checked ? "" : "none";
  }
  fixedBox.addEventListener("change", syncMode);
  randomBox.addEventListener("change", syncMode);

  genBtn.addEventListener("click", () => {
    const n = Math.max(1, Math.min(256, parseInt(genCount.value) || 3));
    const seeds = [];
    while (seeds.length < n) {
      const s = Math.floor(Math.random() * Number.MAX_SAFE_INTEGER);
      if (!seeds.includes(s)) seeds.push(s);
    }
    fixedTa.value = seeds.join("\n");
  });

  const foot = makeFoot({
    onCancel: () => over.dismiss(),
    onConfirm: () => {
      if (randomBox.checked) {
        const n = Math.max(1, Math.min(256, parseInt(randomCount.value) || 1));
        over.dismiss();
        applyAxis(node, axis, "seed", `random:${n}`);
      } else {
        const seeds = fixedTa.value
          .split(/[,;\r\n]+/)
          .map((s) => s.trim())
          .filter(Boolean);
        if (!seeds.length) return;
        over.dismiss();
        applyAxis(node, axis, "seed", seeds.join(", "));
      }
    },
  });
  close.addEventListener("click", () => over.dismiss());
  panel.append(head, body, foot.foot);
  const over = showOverlay(panel);
  syncMode();
}

function openAxisEditor(node, axis, param) {
  if (param === "lora_name" || param === "sampler_name" || param === "scheduler") {
    return openListPicker(node, axis, param);
  }
  if (param === "positive" || param === "negative") return openPromptEditor(node, axis, param);
  if (param === "seed") return openSeedEditor(node, axis);
  if (param === "steps" || param === "cfg" || param === "lora_strength_model") {
    return openRangeEditor(node, axis, param);
  }
}

// ---------------------------------------------------------------------------
// 节点内面板
// ---------------------------------------------------------------------------
function escapeHtml(s) {
  return String(s ?? "").replace(/[&<>"']/g, (c) => ({ "&": "&amp;", "<": "&lt;", ">": "&gt;", '"': "&quot;", "'": "&#39;" }[c]));
}
function escapeAttr(s) {
  return escapeHtml(s);
}

function buildPanel(node) {
  if (node._xyPanel) return node._xyPanel;
  injectStyles();

  const el = document.createElement("div");
  el.className = "xyz-root";
  el.setAttribute("data-xyz", "1");

  const axisOptionsHtml = AXIS_OPTIONS.map(
    (o) => `<option value="${escapeAttr(o.value)}">${escapeHtml(o.label)}</option>`,
  ).join("");

  el.innerHTML = `
    <div class="xyz-sec">
      <div class="xyz-sec-head">对比轴 <span class="xyz-hint">X × Y 矩阵</span></div>
      <div class="xyz-axis" data-axis="x">
        <div class="xyz-axis-head">
          <span class="xyz-badge x">X</span>
          <select class="xyz-select" data-f="x_parameter">${axisOptionsHtml}</select>
          <button class="xyz-edit" type="button" data-act="edit-axis" data-axis="x">✎</button>
        </div>
        <div class="xyz-axis-body">
          <textarea class="xyz-textarea" data-f="x_values" rows="1"></textarea>
          <div class="xyz-summary" data-f="x_summary"></div>
        </div>
      </div>
      <div class="xyz-axis" data-axis="y">
        <div class="xyz-axis-head">
          <span class="xyz-badge y">Y</span>
          <select class="xyz-select" data-f="y_parameter">${axisOptionsHtml}</select>
          <button class="xyz-edit" type="button" data-act="edit-axis" data-axis="y">✎</button>
        </div>
        <div class="xyz-axis-body">
          <textarea class="xyz-textarea" data-f="y_values" rows="1"></textarea>
          <div class="xyz-summary" data-f="y_summary"></div>
        </div>
      </div>
    </div>

    <div class="xyz-sec">
      <div class="xyz-sec-head">固定参数 <span class="xyz-hint">未放入轴的参数生效</span></div>
      <div class="xyz-grid">
        <div class="xyz-field"><label class="xyz-label">Seed</label><input class="xyz-input" type="number" data-f="seed"></div>
        <div class="xyz-field"><label class="xyz-label">Steps</label><input class="xyz-input" type="number" data-f="steps" min="1"></div>
        <div class="xyz-field"><label class="xyz-label">CFG</label><input class="xyz-input" type="number" data-f="cfg" step="0.1" min="0"></div>
        <div class="xyz-field"><label class="xyz-label">Denoise</label><input class="xyz-input" type="number" data-f="denoise" step="0.01" min="0" max="1"></div>
        <div class="xyz-field"><label class="xyz-label">Sampler</label><select class="xyz-select" data-f="sampler_name"></select></div>
        <div class="xyz-field"><label class="xyz-label">Scheduler</label><select class="xyz-select" data-f="scheduler"></select></div>
        <div class="xyz-field span2">
          <label class="xyz-label">LoRA</label>
          <button type="button" class="xyz-lora-pick" data-f="lora_pick" title="点击搜索并选择 LoRA">
            <span class="xyz-lora-current none" data-f="lora_current">None（不加载 LoRA）</span>
            <span class="xyz-lora-action" data-f="lora_action">搜索选择…</span>
          </button>
        </div>
        <div class="xyz-field"><label class="xyz-label">LoRA 模型强度</label><input class="xyz-input" type="number" data-f="lora_strength_model" step="0.05"></div>
        <div class="xyz-field"><label class="xyz-label">LoRA CLIP 强度</label><input class="xyz-input" type="number" data-f="lora_strength_clip" step="0.05"></div>
      </div>
    </div>

    <div class="xyz-status">
      <span class="xyz-count" data-f="stat-count"></span>
      <span class="xyz-note" data-f="stat-note"></span>
    </div>
  `;

  el.style.pointerEvents = "none";

  const refs = {};
  for (const elm of el.querySelectorAll("[data-f]")) refs[elm.dataset.f] = elm;
  for (const axis of ["x", "y"]) {
    el.querySelector(`[data-axis="${axis}"] [data-act="edit-axis"]`).addEventListener("click", () => {
      const param = getWidget(node, `${axis}_parameter`)?.value ?? "steps";
      openAxisEditor(node, axis, param);
    });
  }

  const widget = node.addDOMWidget("xy_panel", "custom", el, {
    serialize: false,
    hideOnZoom: false,
    getHeight: () => el.scrollHeight || 480,
    onDraw: () => {
      el.style.pointerEvents = "none";
      const wrapper = el.parentElement;
      if (wrapper && wrapper.style.pointerEvents !== "none") wrapper.style.pointerEvents = "none";
    },
  });
  widget.serialize = false;
  if (widget.options) widget.options.serialize = false;
  widget.serializeValue = () => undefined;
  widget._xyPanel = true;

  node._xyPanel = { el, widget, refs };
  wirePanelEvents(node);
  refreshSweepPanel(node);

  requestAnimationFrame(() => {
    el.style.pointerEvents = "none";
    const wrapper = el.parentElement;
    if (wrapper) wrapper.style.pointerEvents = "none";
  });
  return node._xyPanel;
}

function wirePanelEvents(node) {
  const { refs } = node._xyPanel;

  for (const axis of ["x", "y"]) {
    const paramSel = refs[`${axis}_parameter`];
    const valTa = refs[`${axis}_values`];
    paramSel.addEventListener("change", () => {
      const param = paramSel.value;
      setValue(node, `${axis}_parameter`, param);
      refreshSweepPanel(node);
      const values = String(getWidget(node, `${axis}_values`)?.value ?? "").trim();
      if (param === "lora_name" && !parseLoraSelection(node, values).length) {
        setTimeout(() => {
          if (getWidget(node, `${axis}_parameter`)?.value === "lora_name") {
            openListPicker(node, axis, param);
          }
        }, 0);
      } else if ((param === "positive" || param === "negative") && !values) {
        setTimeout(() => {
          if (getWidget(node, `${axis}_parameter`)?.value === param) {
            openPromptEditor(node, axis, param);
          }
        }, 0);
      }
    });
    valTa.addEventListener("input", () => {
      setValue(node, `${axis}_values`, valTa.value);
      refreshSweepPanel(node);
    });
  }

  const numberFields = ["seed", "steps", "cfg", "denoise", "lora_strength_model", "lora_strength_clip"];
  for (const name of numberFields) {
    refs[name].addEventListener("input", () => {
      const val = Number(refs[name].value);
      if (Number.isFinite(val)) {
        setValue(node, name, name === "seed" || name === "steps" ? Math.round(val) : val);
        refreshSweepPanel(node);
      }
    });
  }
  for (const name of ["sampler_name", "scheduler"]) {
    refs[name].addEventListener("change", () => {
      setValue(node, name, refs[name].value);
      refreshSweepPanel(node);
    });
  }
  refs.lora_pick?.addEventListener("click", () => {
    if (refs.lora_pick.disabled) return;
    openLoraPicker(node);
  });
}

function fillSelect(el, values, selected) {
  if (!el) return;
  el.innerHTML = values.map((v) => `<option value="${escapeAttr(v)}"${v === selected ? " selected" : ""}>${escapeHtml(v)}</option>`).join("");
}

const NATIVE_FRIENDLY_LABELS = {
  positive: "正向提示词 positive",
  negative: "负向提示词 negative",
};

function setNativeDisabled(node, name, disabled, suffix) {
  const widget = getWidget(node, name);
  if (!widget) return;
  if (widget.disabled !== disabled) widget.disabled = disabled;
  if (widget.options && widget.options.disabled !== disabled) widget.options.disabled = disabled;
  if (widget._state && widget._state.disabled !== disabled) widget._state.disabled = disabled;
  if (widget._xyOrigLabel === undefined) {
    widget._xyOrigLabel = NATIVE_FRIENDLY_LABELS[name] ?? (widget.label ?? name);
  }
  const label = widget._xyOrigLabel + (suffix || "");
  if (widget.label !== label) widget.label = label;
}

function refreshSweepPanel(node) {
  const panel = node._xyPanel;
  if (!panel) return;
  const { refs } = panel;

  if (!refs.sampler_name.dataset.built) {
    fillSelect(refs.sampler_name, getWidget(node, "sampler_name")?.options?.values ?? []);
    refs.sampler_name.dataset.built = "1";
  }
  if (!refs.scheduler.dataset.built) {
    fillSelect(refs.scheduler, getWidget(node, "scheduler")?.options?.values ?? []);
    refs.scheduler.dataset.built = "1";
  }
  const axes = { x: getWidget(node, "x_parameter")?.value, y: getWidget(node, "y_parameter")?.value };

  for (const axis of ["x", "y"]) {
    refs[`${axis}_parameter`].value = axes[axis] ?? "";
    refs[`${axis}_values`].value = getWidget(node, `${axis}_values`)?.value ?? "";
    const desc = describeAxis(node, axis);
    const sum = refs[`${axis}_summary`];
    sum.replaceChildren();
    const shown = desc.items.slice(0, 6);
    for (const item of shown) {
      const chip = document.createElement("span");
      chip.className = "xyz-chip";
      chip.textContent = item;
      chip.title = item;
      sum.appendChild(chip);
    }
    if (desc.items.length > shown.length) {
      const more = document.createElement("span");
      more.className = "xyz-chip more";
      more.textContent = `+${desc.items.length - shown.length}`;
      sum.appendChild(more);
    }
  }

  for (const name of ["seed", "steps", "cfg", "denoise", "lora_strength_model", "lora_strength_clip"]) {
    refs[name].value = fmtNum(getWidget(node, name)?.value);
  }
  refs.sampler_name.value = getWidget(node, "sampler_name")?.value ?? "";
  refs.scheduler.value = getWidget(node, "scheduler")?.value ?? "";
  const pickedLora = getWidget(node, "lora_name")?.value ?? "None";
  if (refs.lora_current) {
    const none = !pickedLora || pickedLora === "None";
    refs.lora_current.textContent = none
      ? (isChinese() ? "None（不加载 LoRA）" : "None (no LoRA)")
      : pickedLora;
    refs.lora_current.title = none ? "None" : pickedLora;
    refs.lora_current.classList.toggle("none", none);
  }
  if (refs.lora_action) {
    refs.lora_action.textContent = isChinese() ? "🔍 搜索选择…" : "🔍 Pick…";
  }

  for (const name of FIXED_DOM_FIELDS) {
    const onAxis = axes.x === name || axes.y === name;
    if (refs[name]) refs[name].disabled = onAxis;
  }
  const loraOnAxis = axes.x === "lora_name" || axes.y === "lora_name";
  if (refs.lora_pick) refs.lora_pick.disabled = loraOnAxis;
  if (loraOnAxis && refs.lora_action) {
    refs.lora_action.textContent = isChinese() ? "由轴控制" : "Set by axis";
  }
  const positiveOnAxis = axes.x === "positive" || axes.y === "positive";
  const negativeOnAxis = axes.x === "negative" || axes.y === "negative";
  setNativeDisabled(node, "positive", positiveOnAxis, positiveOnAxis ? "（由 X/Y 轴控制）" : "");
  setNativeDisabled(node, "negative", negativeOnAxis, negativeOnAxis ? "（由 X/Y 轴控制）" : "");

  const xn = describeAxis(node, "x").items.length || 1;
  const yn = describeAxis(node, "y").items.length || 1;
  const total = xn * yn;
  refs["stat-count"].textContent = `${xn} × ${yn} = ${total} 张`;
  const special = [];
  if (axes.x === "lora_name" || axes.y === "lora_name") special.push("LoRA");
  if (axes.x === "lora_strength_model" || axes.y === "lora_strength_model") {
    const pickedLora = getWidget(node, "lora_name")?.value ?? "None";
    special.push(pickedLora === "None" ? "⚠ 请先选择要对比的 LoRA" : "LoRA 强度");
  }
  if (axes.x === "positive" || axes.y === "positive") special.push("提示词矩阵");
  const rawX = String(getWidget(node, "x_values")?.value ?? "");
  const rawY = String(getWidget(node, "y_values")?.value ?? "");
  if (/random/i.test(rawX) || /随机/i.test(rawX) || /random/i.test(rawY) || /随机/i.test(rawY)) special.push("随机种子");
  refs["stat-note"].textContent = special.length ? special.join(" · ") : "就绪";

  updateNodeSize(node);
}

function updateNodeSize(node) {
  const panel = node._xyPanel;
  if (!panel) return;
  const el = panel.el;
  const wanted = Math.max(MIN_WIDTH, node.size?.[0] ?? MIN_WIDTH);
  const height = el.scrollHeight + 4;
  if (node.size[0] < MIN_WIDTH || Math.abs((node.size[1] || 0) - height) > 2) {
    node.setSize([wanted, height]);
  }
}

function hideBackingWidget(widget) {
  if (!widget || widget._xyHidden) return;
  widget._xyHidden = true;
  widget.hidden = true;
  widget.draw = () => {};
  widget.computeSize = () => [0, 0];
}

function attachSweepPanel(node) {
  try {
    for (const w of node.widgets ?? []) {
      if (w.name !== "positive" && w.name !== "negative" && w.name !== "xy_panel") {
        hideBackingWidget(w);
      }
    }
    node.color = "#2a2f3a";
    node.bgcolor = "#15171c";
    if (!node._xyPanel) buildPanel(node);
    else refreshSweepPanel(node);

    const origComputeSize = node.computeSize;
    if (!node._xyComputeHooked) {
      node._xyComputeHooked = true;
      node.computeSize = function (...args) {
        let size = [MIN_WIDTH, 0];
        if (typeof origComputeSize === "function") size = origComputeSize.apply(this, args) || size;
        const height = node._xyPanel?.el?.scrollHeight + 4 || size[1] || 200;
        return [Math.max(MIN_WIDTH, size[0]), Math.max(size[1], height)];
      };
    }
    updateNodeSize(node);
  } catch (error) {
    console.error("[XYZCompare] attachSweepPanel failed", error?.stack || error);
  }
}

// ---------------------------------------------------------------------------
// 网格节点联动
// ---------------------------------------------------------------------------
function updateGridLinkage(node) {
  const layoutInput = node.inputs?.find((i) => i.name === "layout_info");
  const connected = Boolean(layoutInput?.link);
  const columns = getWidget(node, "columns");
  if (columns) {
    if (columns.disabled !== connected) columns.disabled = connected;
    if (columns.options) columns.options.disabled = connected;
  }
  node.setDirtyCanvas?.(true, true);
}

function attachGridLinkage(node) {
  if (node._xyGridAttached) {
    updateGridLinkage(node);
    return;
  }
  node._xyGridAttached = true;
  const onConn = node.onConnectionsChange;
  node.onConnectionsChange = function (...args) {
    const r = onConn?.apply(this, args);
    updateGridLinkage(this);
    return r;
  };
  updateGridLinkage(node);
}

app.registerExtension({
  name: "ComfyUI.XYZCompare.Linkage",
  async beforeConfigureGraph(graphData) {
    // 兼容旧工作流：旧版节点在 positive/negative 之后还有一个 preset 控件，
    // 序列化 widgets_values 为 16 项；移除 preset 后新节点为 15 项。
    // 在配置前把旧格式的第 3 项（preset）删掉，避免后续数值整体错位。
    const nodes = graphData?.nodes;
    if (!Array.isArray(nodes)) return;
    for (const node of nodes) {
      if (node?.type !== SWEEP_TYPE) continue;
      if (Array.isArray(node.widgets_values) && node.widgets_values.length === 16) {
        node.widgets_values.splice(2, 1);
      }
    }
  },
  nodeCreated(node) {
    if (isSweep(node)) attachSweepPanel(node);
    else if (isGrid(node)) attachGridLinkage(node);
  },
  loadedGraphNode(node) {
    if (isSweep(node)) attachSweepPanel(node);
    else if (isGrid(node)) attachGridLinkage(node);
  },
});
