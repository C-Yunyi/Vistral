# Consistency Ideas

基于当前 warp-ego-memory 设计的扩展方向，涵盖 history 检索策略和 memory 质量改进。

---

## 1. Coverage 互补检索

**核心**：不选视角最相似的，选 warp 覆盖互补性最高的历史窗口。

当前帧 warp 有空洞，找历史窗口里能最好填上这些空洞的那个：

```
score = overlap(hole_mask[c], coverage_mask[c_mem])
```

- `hole_mask[c]`：当前窗口 warp 的空洞区域（像素级 binary mask）
- `coverage_mask[c_mem]`：历史窗口 warp 的有效覆盖区域

**优势**：直接针对问题（空洞）而不是用视角相似度作代理，理论上比朝向相似度更有效。

**实现要点**：
- 预计算每个窗口的 warp coverage mask（已有 warp 数据）
- 检索时对候选窗口计算 `(hole_mask & coverage_mask).sum()` 排序

---

## 2. 多尺度时间级联

**核心**：history_long / history_mid / history_short 分别放不同时间距离的历史 warp，给模型显式的多时间尺度记忆。

| slot | RoPE pos | 内容 |
|------|----------|------|
| history_short (1 latent, pos 19) | c-1 窗口 warp（最近） | 已有 |
| history_mid (2 latents, pos 17-18) | c-2 窗口 warp（中距离） | 目前空着 |
| history_long (16 latents, pos 1-16) | 视角最相似窗口 warp | 当前做的 |

**优势**：短/中/长三个时间尺度同时可见，模型可以利用"刚发生什么"+"之前场景是什么样"两种信息。

**实现要点**：
- `prev_chunk_history_sizes = (n_long, 2, 1)` 同时填 mid 和 short
- mid 取 `c-2`（固定时序），long 取相似度/覆盖检索

---

## 3. 互补视角（最不相似）

**核心**：同时检索两个历史窗口，分别放进 history_long 的前半段和后半段：
- 前半段：视角**最相似**的窗口（"同一个地方之前长什么样"）
- 后半段：视角**最不相似**的窗口（"场景另一个角度的补充信息"）

让模型同时获得时序一致性和视角互补性。

**实现要点**：
- 检索时同时取 top-1 similar + top-1 dissimilar
- 各取 8 个 latent（共 16 个），拼接进 history_long
- 训练时需固定此布局让模型学到位置语义

---

## 4. Warp 差分作为额外 Conditioning

**核心**：计算当前 warp 和历史 warp 的差分，作为额外输入告诉模型"哪里发生了变化"：

```
delta = current_warp - past_warp  # 高亮变化区域
```

**用途**：
- 差分图高亮动态物体（人手移动、物体变化）
- 引导模型生成更一致的静态背景 + 更合理的动态前景
- 可以配合 hole mask 一起用（变化区域 ∩ 非空洞区域 = 真实运动）

**实现要点**：
- 差分图可以拼接到 warp conditioning channel 上（额外 channel），或者 encode 成 latent 加进 conditioning
- 注意归一化（差分值域 [-1, 1]）

---

## 5. Confidence-weighted Memory Ingestion

**核心**：Pi3X（MASt3R/DUSt3R）每个像素输出 confidence score，当前 KeyframeMemory 对所有点一视同仁。用 confidence 过滤低质量点，减少点云里的幻影（ghost）。

**问题背景**：低 confidence 点（光滑表面、远处物体、反光材质）深度估计误差大，unproject 到错误的 3D 位置后在渲染时产生 ghost，污染 memory 渲染结果。

**实现要点**：

1. 确认 Pi3X cache 里有没有 confidence（`.npz` 文件的 key 列表）：
   ```bash
   python3 -c "import numpy as np; f=np.load('<key>.npz',allow_pickle=True); print(list(f.keys()))"
   ```

2. `KeyframeMemory.add_frame()` 加 `conf` 参数：
   ```python
   def add_frame(self, depth, rgb, K, T_world_cam, timestamp, source, conf=None):
       if conf is not None:
           depth = depth.copy()
           depth[conf < self.conf_threshold] = 0  # 0 → unproject 时跳过
   ```

3. Voxelization 改为 confidence 优先（同一 voxel 内保留 confidence 最高的点，而非最新的）：
   ```python
   # recency_voxelize → confidence_voxelize
   if new_conf > old_conf + margin:
       replace()
   ```

4. 新增 `conf_threshold` 参数（推荐初始值 0.25），通过 `--mem_conf_threshold` 传入。

**预期收益**：减少 ghost，memory 渲染质量提升，对 KeyframeMemory 效果直接有帮助，且是纯推理端改动（无需重新训练）。

---

## 6. Overlap Chunk Generation（推理端，零训练成本）

**核心**：生成 33 + N 帧，保留前 33 帧作为输出，把后 N 帧（overlap 区域）作为下一个 chunk 的 warm-start——在 latent 空间对 overlap 区域做平均而非纯高斯噪声初始化。

**优势**：直接减少 chunk boundary 跳变，纯推理端改动，不需要任何训练。类似 EverAnimate 的 overlap 设计。

**实现要点**：
- `generate_next_chunk()` 时多生成 N 帧（e.g., N=5），取前 33 帧输出
- 把后 N 帧的 latent 保存到 `pipe_state["overlap_latents"]`
- 下一个 chunk 初始化噪声时：`z = alpha * overlap_latent + (1-alpha) * noise`（alpha ≈ 0.3–0.5）
- 需要确认 Helios pipeline 支持 partial noise initialization

---

## 7. Camera Trajectory → RoPE（四个子方向）

**背景**：当前 WAH RoPE 是纯时序 index（history_long 用 1–16，target 用 20–28）。B4 Warped RoPE 已经把 warp token 的 2D image 坐标换成 ego 投影坐标，是 camera-aware 的第一步，但只覆盖 warp slot，不覆盖 history_long。以下四个方向把 camera trajectory 显式融入 RoPE 设计。

---

### 7A. Camera Pose → 时序 RoPE 坐标（最简单）

**核心**：history_long 的 16 个 token 不用等间距 index 1–16，改用 ego 相机朝向角度映射到位置空间。

```python
# 当前
pos = torch.arange(1, 17)
# Camera-aware：视角相似的 chunk → 位置相近
pos = map_forward_vec_to_rope_index(ego_forward_vec[chunk_t])
```

**效果**：视角相似的历史 chunk 在 RoPE 空间中位置靠近，attention 更易对齐；视角差异大的 chunk 自动分开。

**实现要点**：
- ego camera forward vector 已在 `ego_calib` 中可得
- 需要定义球面朝向 → 1D index 的映射（e.g., spherical harmonic projection 或 azimuth/elevation 归一化）
- 难点：球面空间非欧，简单线性映射有误差

**难度**：低 | **收益**：中

---

### 7B2D. Ego 投影坐标 RoPE for history_long（推荐，近期可做）

**核心**：与 B4 Warped RoPE 对称——把 history_long 里的 ego frame token 也算出 ego-space (y, x) 坐标作为 RoPE position，而非时序 index。

```
history_long token (h, w, t) → ego camera 在时刻 t 的投影坐标 (y_ego, x_ego)
```

**效果**：warp token 和 history_long token 用同一套空间坐标系，模型可以直接通过坐标对齐两者，不需要隐式学习视角对应关系。

**实现要点**：
- 复用 `build_chunk_warp_rope_positions` 中的 ego 投影逻辑
- 对 history_long 中每个 ego frame，根据 `ego_calib[t]` 反投影 patch 中心到 ego-space (y, x)
- 不需要深度（ego 自身坐标系，直接用 image 坐标即可）
- 与 B4 训练代码耦合，需同步修改 `indices_latents_history_long` 的计算

**难度**：中 | **收益**：高 | **与现有工作距离**：近（复用 B4 逻辑）

---

### 7B3D. World-Space 3D RoPE（最理想）

**核心**：每个 latent token 通过深度反投影到 3D world 坐标，RoPE 三个轴换成 (Px, Py, Pz)：

```
token (h, w, t) → P = R_t⁻¹ · K⁻¹ · [h, w, depth(h,w,t)]
```

**效果**：同一 3D 位置的 token 无论从哪个视角看都拥有相同 RoPE position，跨 chunk、跨视角的 attention 自然对齐。

**实现要点**：
- 每个 token 需要深度（Pi3X 已有 exo 侧深度，ego 侧需另算）
- 3D 频率设计（RoPE frequency 要适配世界坐标尺度）
- 可以先只对 warp token（已有 Pi3X 深度）做完整 3D RoPE，其余保持 2D

**难度**：高 | **收益**：很高

---

### 7C. Plücker 坐标 RoPE（CameraCtrl 路线）

**核心**：用相机光线的 Plücker 表示 $(d,\, m) = (d,\, o \times d)$ 编码每个 token 的位置（$d$ = 光线方向，$o$ = 光线原点）。

**效果**：对平移和旋转均敏感，连续可微，已在 MotionCtrl / CameraCtrl 等工作中验证有效。

**实现要点**：
- Plücker 坐标是 6 维，需将 RoPE 频率维度扩展或投影到现有维度
- 与 WAH RoPE 的集成需重构 `indices_latents_history_long` 及相关 attention 代码
- 参考 CameraCtrl (He et al., 2024) 实现

**难度**：高 | **收益**：高

---

### 优先级建议

| 方向 | 难度 | 收益 | 推荐顺序 |
|------|------|------|----------|
| 7B2D：ego 投影 RoPE for history_long | 中 | 高 | ★ 先做 |
| 7A：朝向角映射 time index | 低 | 中 | 次之 |
| 7B3D：world-space 3D RoPE | 高 | 很高 | 后续 |
| 7C：Plücker 坐标 | 高 | 高 | 后续 |
