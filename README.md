# XY Parameter Sweep (Native) / XY 参数对比与排版

原生 ComfyUI XY 参数对比采样 + 对比图排版扩展，不依赖 HaDeS 或其他第三方节点。
功能拆成两个可独立连接的节点：

- `XY Parameter Sweep (Native)`（类名 `XYParameterSweep`）：按 X/Y 参数组合批量采样，支持提示词矩阵、多 LoRA 对比、随机种子、数值范围生成，节点使用自绘面板。
- `XY Image Grid & Layout`（类名 `XYImageGrid`）：把多张图排成带标题、坐标轴标签、配色和边框的对比图；既可以接收 XY 采样元数据，也可以单独排版任意 `IMAGE` 批次。

## 安装与更新

项目位于 `ComfyUI/custom_nodes/ComfyUI_XYZ_Compare`。更新 Python 代码后需要**重启 ComfyUI**；重启后刷新浏览器页面（Ctrl+F5），让 `web/xy_linkage.js` 前端联动生效。

## 示例工作流

`workflows/xy_parameter_sweep_sample.json`：

```text
CheckpointLoaderSimple → EmptyLatentImage → XYParameterSweep → XYImageGrid → SaveImage
```

导入后：

1. 在 `CheckpointLoaderSimple` 选择本机模型（示例里是占位符 `SELECT_A_CHECKPOINT.safetensors`，导入时提示缺少该模型属于正常现象）。
2. 示例用 `custom` 扫描 `CFG = 5, 7` × `Seed = 1, 2`，生成 2×2 对比图。
3. 直接运行即可。`XYParameterSweep` 的 `images` 接 `XYImageGrid.images`，`layout_info` 接 `XYImageGrid.layout_info`。

## 快速上手：常用对比场景

### 提示词矩阵

1. 把 `x_parameter` 或 `y_parameter` 设为 `提示词（正向）/ 提示词（负向）`。
2. 点该轴卡片右侧的 `✎` 打开「提示词矩阵」编辑器：每行一条提示词，可添加、删除、上下移动、从固定提示词复制。
3. 确认后按每行一条写入 `x_values` / `y_values`，直接运行即可。每条提示词里的逗号、括号等不会被拆开。

### 提示词支持外部连接

`positive` / `negative` 是节点上的**原生 STRING 文本控件**，支持外部连接：

- 在节点上右键 `positive` / `negative` 控件，选择「Convert positive/negative to input」把它转成输入插槽，然后从任意输出文本（STRING）的节点拖线连接。
- 未连接时仍可直接在控件里输入提示词。

### 外部 CONDITIONING（Flux / Krea2 / Qwen-Image 等）

对于需要特殊文本编码的模型（例如 **Krea2** 需要 12×2560=30720 特征的 Qwen3-VL 堆叠条件、Flux / Qwen-Image 也有各自编码），直接把文本接进来再内部编码会得到错误的 conditioning：

- 节点提供可选输入 **`positive_cond`** / **`negative_cond`**（CONDITIONING 类型，连接后自动出现在节点输入插槽）。
- 把一个用对应加载器（如 CLIPLoader type `krea2`）编码好的正向/负向 conditioning 接进来，节点会**直接使用外部 conditioning，跳过内部文本编码**。
- 例如 Krea2 报错 `Krea2 expects conditioning with 12x2560=30720 features ... but got 2560` 时，就用 Krea2 的提示词编码节点把 conditioning 接到 `positive_cond` / `negative_cond`。
- 注意：外部 conditioning 只对「未放在 X/Y 轴上的提示词」生效；如果某提示词被放到轴上做提示词矩阵，仍然按轴值文本逐格内部编码。

### 每次运行随机 N 个种子

1. 把某个轴设为 `Seed 种子`，点 `✎` 打开种子编辑器，选择「每次运行随机 N 个种子」并填数量。
2. 确认后轴值写入 `random:N`（例如 `random:3`）。**每次队列运行都由后端重新生成随机种子**，对比图会显示实际用到的种子值。
3. 想固定结果时用固定种子列表即可。

### 采样器 / 调度器多选

把轴设为 `Sampler 采样器` 或 `Scheduler 调度器` 后点 `✎`，在弹窗里搜索并勾选要对比的项，勾选顺序就是排列顺序。

### CFG / 步数用「下限 / 上限 / 步进」生成

把轴设为 `CFG` 或 `Steps 步数`（或 `LoRA 模型强度`）后点 `✎`，填下限、上限、步进，自动生成档位列表并写回轴值。

### 多 LoRA 对比

1. 把某个轴设为 `LoRA（多模型对比）`（会自动弹出多选窗口；之后可随时点 `✎` 重选）。
2. 在弹窗中搜索并勾选 LoRA；`None（不加载 LoRA，作为对照基线）` 可保留或取消，勾选顺序就是轴排列顺序。
3. 可把另一轴设为 `LoRA 模型强度`、Seed 或 CFG，对比同一批 LoRA 在不同强度/种子/CFG 下的效果。

### 单个 LoRA 强度对比 / LoRA 关键字搜索

- 节点面板「固定参数」里的 **LoRA** 按钮会显示当前选中的 LoRA；点击后弹出带**关键字搜索框**的单选窗口（与 LoRA 多选弹窗同样的交互）：输入 `girl`、`Krea2`、`细节` 等关键字实时过滤（支持路径匹配），点击某一行选中后按「确定」，或双击某一行、在搜索框按回车直接选中第一个匹配项。顶部 `None（不加载 LoRA）` 表示不加载。
- 对比单个 LoRA 的模型强度：把某轴设为 `LoRA 模型强度`，点 `✎`，默认范围 `0 ~ 1`、步进 `0.2`（可修改）；然后点击上方 LoRA 按钮搜索并选中要对比的 LoRA。
- 该轴只影响节点自己 `lora_name` 中选中的 LoRA，**不会**改变外部 LoRA 加载节点（如 LoRA Stack）里的强度。
- 如果所选 LoRA 与当前 `MODEL` 架构不匹配（没有匹配到任何权重层），强度对比不会有任何效果；节点现在会直接报错提示 `LoRA '...' has no layers matching the current MODEL architecture...`，而不是静默输出相同结果。

## 节点 1：XY Parameter Sweep (Native)

### 输入

- `model` / `clip` / `vae` / `latent_image`：分别接模型、CLIP、VAE、单个 latent（`batch_size` 必须为 1）。
- `positive` / `negative`：正向 / 负向提示词（原生文本控件，可右键转换为输入以外部连接）；也可作为 X/Y 轴参数参与「提示词矩阵」。
- `x_parameter` / `x_values`、`y_parameter` / `y_values`：自定义轴参数与值列表。
  - 数值参数（seed / steps / cfg / lora_strength_model）用逗号、分号或换行分隔。
  - `sampler_name` / `scheduler` / `lora_name` 用逗号或每行一个。
  - `positive` / `negative`（提示词矩阵）**按每行一条提示词**解析，逗号是提示词的一部分。
  - `seed` 轴支持 `random:N`（或 `随机:N`）表示每次运行随机 N 个种子。
- 固定参数：`seed`、`steps`、`cfg`、`sampler_name`、`scheduler`、`denoise`、`lora_name`、`lora_strength_model`、`lora_strength_clip`。被 X/Y 轴选中的参数会忽略固定值，使用轴上的值列表。

### 可扫描参数

`seed`、`steps`、`cfg`、`sampler_name`、`scheduler`、`lora_name`、`lora_strength_model`、`positive`、`negative`。

`denoise` 与 `lora_strength_clip` 不是 X/Y 轴参数，但仍是可用的固定输入。

### 约束与说明

- X 和 Y 不能选择同一个参数；各自至少一个值；总数上限 256 个组合。
- `seed` 为非负整数（或 `random:N`），`steps >= 1`，`cfg >= 0`，`denoise` 在 0–1 之间。
- 提示词矩阵的每条提示词是一行；逗号/括号原样保留，图片标签会自动截断过长的提示词。
- 扫描 `lora_name` 时：每个值就是一个要应用的 LoRA，`None` 表示该列/行不加载 LoRA 的对照基线；可以和 `lora_strength_model` 放在另一轴对比同一批 LoRA 在不同强度下的效果。
- 不扫描 `lora_name` 而扫描 `lora_strength_model` 前，必须在固定的 `lora_name` 选择一个 LoRA，否则运行时会提示。
- `lora_name` 轴的每个值会解析到本机 LoRA 文件：完整相对路径优先，其次唯一文件名、唯一无扩展名路径、唯一子串模糊匹配；匹配到多个会报错并列出候选。重复值自动去重。
- 该节点每次运行都会重新采样（`IS_CHANGED` 返回 NaN），因此 `random:N` 种子每次运行都会真正重新随机，不会被输出缓存复用。

### 输出

- `images`：生成图片批次，顺序为行优先：`index = y_index * X数量 + x_index`。
- `latents`：对应 latent 批次。
- `layout_info`：`XY_LAYOUT` 类型，记录轴参数、标签、行列数、标题等，供 `XYImageGrid` 排版。
- `info`：本次扫描摘要。

## 节点 2：XY Image Grid & Layout

接在 `XYParameterSweep` 后面时连接 `images` + `layout_info`；也可以不接 `layout_info`，当成通用的多图排版节点使用。

### 输入

- `images`：要排版的 `IMAGE` 批次。
- `layout_info`（可选，`XY_LAYOUT`）：来自 `XYParameterSweep`，连接后自动使用其列数、行数和 X/Y 标签。
- `title`：标题文字；留空时使用 `layout_info` 的默认标题（`x参数 × y参数`）。
- `show_headers`：是否显示 `X: ...` / `Y: ...` 轴标题、列标签与行标签。
- `columns`：独立排版时的列数；连接 `layout_info` 时自动禁用。
- `gap` / `margin` / `font_size`：间距、外边距、字号。
- `background_color` / `text_color` / `accent_color` / `border_color` / `border_width`：配色与边框。

### 输出

- `image`：排版后的对比图。
- `info`：排版信息。

## 前端联动说明

`web/xy_linkage.js` 会把 `XYParameterSweep` 渲染成一张自绘面板（原生控件仍保留用于序列化与 API）：

- **面板分区**：对比轴（X / Y）→ 固定参数 → 状态栏（`X 数量 × Y 数量 = 总张数`）。
- `positive` / `negative` 保持为原生文本控件（位于节点上方），因此可以直接输入，也可以右键转换为输入插槽后外部连接。
- **轴卡片**：每张卡片有 X/Y 徽标、参数下拉、可编辑的值输入框、`✎` 编辑按钮，以及当前值摘要标签（chips）。
- **编辑器**：按轴参数类型打开不同弹窗：
  - `Sampler / Scheduler / LoRA`：可搜索的多选列表（LoRA 的 `None` 基线置顶）。
  - `提示词（正向 / 负向）`：提示词矩阵编辑器，每行一条。
  - `Seed`：固定列表 / 每次运行随机 N 个。
  - `Steps / CFG / LoRA 模型强度`：下限、上限、步进生成档位（LoRA 模型强度默认 `0 / 1 / 0.2`）。
- **固定参数 LoRA**：显示当前选中的 LoRA，点击打开可搜索的单选弹窗（列表置顶 `None（不加载 LoRA）`）；被 `lora_name` 轴占用时按钮禁用并显示「由轴控制」。
- **联动**：某参数被 X/Y 轴占用时，对应固定控件（或 `positive` / `negative` 原生控件）自动禁用并标记「由轴控制」。
- **拖拽/框选**：面板空白区域会把指针事件交还画布，节点仍可从标题栏或空白处拖动、框选。
- `XYImageGrid`：`layout_info` 连接后 `columns` 控件禁用；断开后恢复可用。

## 常见问题

- **看不到联动**：确认已重启 ComfyUI，并强制刷新浏览器（Ctrl+F5）。
- **提示 `SELECT_A_CHECKPOINT.safetensors` 缺失**：示例工作流使用占位符，导入后选择任意本机 checkpoint 即可。
- **提示词无法外部连接**：右键 `positive` / `negative` 控件，选择「Convert to input」转成输入插槽后，即可从 STRING 输出节点拖线连接。
- **提示 `Choose a LoRA in lora_name...`**：当前轴扫描的是 `lora_strength_model`，但固定 `lora_name` 是 `None`。请给固定 `lora_name` 选一个 LoRA；要对比多个 LoRA 请把某轴设为 `LoRA（多模型对比）`。
- **提示 `Unknown LoRA name` 或 `Ambiguous LoRA name`**：`lora_name` 轴里有无法匹配或匹配到多个文件的名称。推荐用 `✎` 多选；手动填写时一行一个，重名时写带目录的相对路径。
- **提示 `No LoRA selected`**：轴参数是 `lora_name`，但 `x_values` / `y_values` 为空。点 `✎` 选择（即使只跑基线也要保留 `None`）。
- **多 LoRA 对比图看起来只有一种结果**：检查是否只勾选了 `None`；`None` 是基线、不加载 LoRA。
- **LoRA 模型强度对比看起来没变化**：
  1. 确认节点面板里的固定 **LoRA** 按钮上显示的是要对比的 LoRA（不是 `None（不加载 LoRA）`）；如果不对，点击按钮重新搜索选择。
  2. 该轴不控制外部 LoRA 加载节点（如 LoRA Stack）里的强度，只控制本节点 `lora_name` 选中的 LoRA。
  3. 确认 LoRA 与当前模型架构匹配。不匹配的 LoRA 不会加载任何层；新版会在运行时报错说明，而不再静默输出一样的结果。
  4. 节点面板状态栏在 `lora_name` 为 `None` 时会显示「⚠ 请先选择要对比的 LoRA」。
- **随机种子每次运行都一样**：确认轴值写的是 `random:N`（而不是固定数字）。
- **提示 latent batch 必须为 1**：把 `EmptyLatentImage` 的 `batch_size` 设为 1。
