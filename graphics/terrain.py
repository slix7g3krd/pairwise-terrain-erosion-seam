"""地形水力侵蚀与分块接缝修复实现。

六个修复点：
1. chunk_iteration_sync   —— 分块迭代同步：所有块推进到同一全局迭代数，接缝不再因进度不同而突变。
2. cross_chunk_sample     —— 跨块边界采样：越界读取钳制到最近已加载块边缘，水流不再被反弹回本块。
3. sediment_capacity_align —— 泥沙容量时间对齐：容量用当前帧水量（含本场降雨）而非上一帧。
4. flow_state_persist     —— 流量状态持久：卸载/重载时同时保存高度、水量、泥沙与迭代计数。
5. erosion_reduction_order —— 沉积归约定序：多线程沉积贡献按 (格点, 雨滴) 排序后归约，结果可复现。
6. seam_height_constraint —— 接缝高度约束：相邻已加载块共享边的高度取平均，消除沟壑深度突变。
"""

from __future__ import annotations

import hashlib
import math
import random
from dataclasses import dataclass, field

# 侵蚀参数
RAIN_PER_STEP = 0.02      # 每步每格降雨（当前帧水量的一部分）
EVAPORATION = 0.05        # 每步蒸发比例
CAPACITY_K = 4.0          # 泥沙容量系数
ERODE_RATE = 0.3          # 侵蚀速率
DEPOSIT_RATE = 0.3        # 沉积速率
DROPLET_STEPS = 24        # 每滴最大步数
DROPLETS_PER_STEP = 8     # 每块每迭代雨滴数
MIN_SLOPE = 0.01          # 容量计算的最小坡度


@dataclass
class Chunk:
    """一个地形块：高度 + 水流量 + 泥沙量 + 已推进的迭代数。"""

    cx: int
    cy: int
    size: int
    height: list = field(default_factory=list)
    water: list = field(default_factory=list)
    sediment: list = field(default_factory=list)
    iteration: int = 0

    def __post_init__(self):
        if not self.height:
            self.height = [[0.0] * self.size for _ in range(self.size)]
        if not self.water:
            self.water = [[0.0] * self.size for _ in range(self.size)]
        if not self.sediment:
            self.sediment = [[0.0] * self.size for _ in range(self.size)]


@dataclass
class Terrain:
    """分块地形：块字典 + 全局迭代数（所有块同步推进到该值）。"""

    chunk_size: int = 8
    seed: int = 0
    chunks: dict = field(default_factory=dict)
    iteration: int = 0

    def chunk(self, cx, cy):
        return self.chunks.get((cx, cy))


# ---------------------------------------------------------------------------
# 确定性基础
# ---------------------------------------------------------------------------

def _hash_noise(ix, iy, seed):
    """确定性格点噪声 [0, 1)，与 Python 哈希随机化无关。"""
    key = f"{seed}:{ix}:{iy}".encode("utf-8")
    h = int.from_bytes(hashlib.blake2b(key, digest_size=8).digest(), "big")
    return (h % 100000) / 100000.0


def _base_height(gx, gy, seed):
    """初始地形高度：光滑基面 + 确定性噪声。"""
    return (
        10.0
        + 3.0 * math.sin(gx * 0.35 + seed)
        + 2.0 * math.cos(gy * 0.29 - seed * 0.5)
        + _hash_noise(gx, gy, seed)
    )


def _as_terrain(obj):
    if isinstance(obj, Terrain):
        return obj
    if isinstance(obj, Chunk):
        t = Terrain(chunk_size=obj.size)
        t.chunks[(obj.cx, obj.cy)] = obj
        return t
    return load_terrain(obj)


def _as_chunk(obj):
    if isinstance(obj, Chunk):
        return obj
    t = _as_terrain(obj)
    key = sorted(t.chunks)[0]
    return t.chunks[key]


# ---------------------------------------------------------------------------
# 加载 / 回退
# ---------------------------------------------------------------------------

def load_terrain(spec=1):
    """按规格构建分块地形。int 视为随机种子，dict 可给 seed/chunk_size/extent。"""
    if isinstance(spec, Terrain):
        return spec
    cfg = spec if isinstance(spec, dict) else {}
    seed = cfg.get("seed", spec if isinstance(spec, (int, float)) else 1)
    chunk_size = int(cfg.get("chunk_size", 8))
    extent = int(cfg.get("extent", 2))  # extent x extent 个块
    terrain = Terrain(chunk_size=chunk_size, seed=int(seed))
    for cy in range(extent):
        for cx in range(extent):
            chunk = Chunk(cx=cx, cy=cy, size=chunk_size)
            for j in range(chunk_size):
                for i in range(chunk_size):
                    gx = cx * chunk_size + i
                    gy = cy * chunk_size + j
                    chunk.height[j][i] = _base_height(gx, gy, terrain.seed)
            terrain.chunks[(cx, cy)] = chunk
    return terrain


def fallback_terrain(spec=1):
    """加载失败时的安全回退：单块平坦地形，状态完整（高度/水量/泥沙）。"""
    chunk_size = 8
    if isinstance(spec, dict):
        chunk_size = int(spec.get("chunk_size", 8))
    terrain = Terrain(chunk_size=chunk_size, seed=0)
    terrain.chunks[(0, 0)] = Chunk(cx=0, cy=0, size=chunk_size)
    return terrain


# ---------------------------------------------------------------------------
# 修复 2：跨块边界采样
# ---------------------------------------------------------------------------

def _sample_nearest(terrain, ix, iy):
    """整数格点采样；目标块未加载时钳制到最近已加载块的边缘格。

    旧行为是越界即把雨滴反弹回本块，形成环形冲沟；这里改为边缘复制，
    让水流自然读出边界外的合理高度。
    """
    size = terrain.chunk_size
    cx = math.floor(ix / size)
    cy = math.floor(iy / size)
    chunk = terrain.chunks.get((cx, cy))
    if chunk is not None:
        return chunk.height[iy - cy * size][ix - cx * size]
    # 未加载：找最近的已加载块，并钳制到其朝向目标的边缘
    (bcx, bcy), best = min(
        terrain.chunks.items(),
        key=lambda kv: (kv[0][0] - cx) ** 2 + (kv[0][1] - cy) ** 2,
    )
    lx = min(max(ix - bcx * size, 0), size - 1)
    ly = min(max(iy - bcy * size, 0), size - 1)
    return best.height[ly][lx]


def cross_chunk_sample(terrain, gx=0.0, gy=0.0):
    """全局浮点坐标双线性采样，可跨块边界读取邻居高度。"""
    terrain = _as_terrain(terrain)
    x0 = math.floor(gx)
    y0 = math.floor(gy)
    fx = gx - x0
    fy = gy - y0
    h00 = _sample_nearest(terrain, x0, y0)
    h10 = _sample_nearest(terrain, x0 + 1, y0)
    h01 = _sample_nearest(terrain, x0, y0 + 1)
    h11 = _sample_nearest(terrain, x0 + 1, y0 + 1)
    top = h00 + (h10 - h00) * fx
    bot = h01 + (h11 - h01) * fx
    return top + (bot - top) * fy


# ---------------------------------------------------------------------------
# 修复 3：泥沙容量时间对齐
# ---------------------------------------------------------------------------

def sediment_capacity_align(chunk, slope=MIN_SLOPE):
    """用**当前帧**水量（含本场降雨）计算每格泥沙容量。

    旧实现用上一帧水量，暴雨突变后河道已过载却仍按旧容量沉积，
    导致三角洲漂移。调用方须先写入本帧降雨再调用本函数。
    """
    chunk = _as_chunk(chunk)
    size = chunk.size
    capacity = [[0.0] * size for _ in range(size)]
    for j in range(size):
        for i in range(size):
            capacity[j][i] = CAPACITY_K * chunk.water[j][i] * max(slope, MIN_SLOPE)
    return capacity


# ---------------------------------------------------------------------------
# 修复 5：沉积归约定序
# ---------------------------------------------------------------------------

def erosion_reduction_order(contributions=None):
    """把多线程产生的沉积贡献按 (格点, 雨滴序号) 定序归约。

    输入为 (cell_index, drop_index, delta) 三元组列表，顺序任意；
    输出 {cell_index: 总增量}，同一雨滴序列多次烘焙结果完全一致。
    """
    if contributions is None or isinstance(contributions, (int, float)):
        # 演示/自洽路径：生成一份确定性贡献集
        n = int(contributions) if contributions else 1
        contributions = [
            (i % 4, i, (i % 3 - 1) * 0.01) for i in range(max(n, 1) * 4)
        ]
    ordered = sorted(contributions, key=lambda c: (c[0], c[1]))
    reduced = {}
    for cell, _drop, delta in ordered:
        reduced[cell] = reduced.get(cell, 0.0) + delta
    return reduced


# ---------------------------------------------------------------------------
# 侵蚀核心
# ---------------------------------------------------------------------------

def _drop_seed(chunk, terrain_seed, drop_index):
    return (
        (terrain_seed * 1442695040888963407)
        ^ (chunk.cx * 73856093)
        ^ (chunk.cy * 19349663)
        ^ (chunk.iteration * 83492791)
        ^ (drop_index * 2971215073)
    ) & 0xFFFFFFFFFFFFFFFF


def erode_chunk(chunk, terrain=None, droplets=DROPLETS_PER_STEP):
    """对单个块推进一次雨滴侵蚀迭代。

    - 本帧降雨先入账（供容量时间对齐）；
    - 梯度通过 cross_chunk_sample 跨块读取，越界不反弹；
    - 沉积贡献收集后由 erosion_reduction_order 定序归约再写回。
    """
    if isinstance(chunk, (int, float)):
        terrain = load_terrain(chunk)
        chunk = terrain.chunks[sorted(terrain.chunks)[0]]
    if terrain is None:
        terrain = _as_terrain(chunk)
    size = chunk.size

    # 本帧降雨：水量先更新，容量计算即可对齐当前帧
    for j in range(size):
        for i in range(size):
            chunk.water[j][i] += RAIN_PER_STEP

    contributions = []
    for d in range(droplets):
        rng = random.Random(_drop_seed(chunk, terrain.seed, d))
        gx = chunk.cx * size + rng.uniform(0.5, size - 0.5)
        gy = chunk.cy * size + rng.uniform(0.5, size - 0.5)
        carried = 0.0
        for _ in range(DROPLET_STEPS):
            eps = 1.0
            hx1 = cross_chunk_sample(terrain, gx + eps, gy)
            hx0 = cross_chunk_sample(terrain, gx - eps, gy)
            hy1 = cross_chunk_sample(terrain, gx, gy + eps)
            hy0 = cross_chunk_sample(terrain, gx, gy - eps)
            dx = (hx1 - hx0) / (2 * eps)
            dy = (hy1 - hy0) / (2 * eps)
            grad = math.hypot(dx, dy)
            if grad < 1e-9:
                break
            # 沿负梯度前进一步
            gx -= dx / grad
            gy -= dy / grad
            lx = gx - chunk.cx * size
            ly = gy - chunk.cy * size
            if not (0.0 <= lx <= size - 1 and 0.0 <= ly <= size - 1):
                break  # 雨滴流出本块：自然流出，不反弹
            ix = min(int(lx), size - 1)
            iy = min(int(ly), size - 1)
            # 容量用当前帧水量（修复 3）
            capacity = CAPACITY_K * chunk.water[iy][ix] * max(grad, MIN_SLOPE)
            cell = iy * size + ix
            if carried > capacity:
                delta = (carried - capacity) * DEPOSIT_RATE
                carried -= delta
                contributions.append((cell, d, delta))
            else:
                delta = (capacity - carried) * ERODE_RATE
                carried += delta
                contributions.append((cell, d, -delta))

    # 定序归约后统一写回（修复 5）
    for cell, delta in erosion_reduction_order(contributions).items():
        iy, ix = divmod(cell, size)
        chunk.height[iy][ix] += delta

    # 蒸发
    for j in range(size):
        for i in range(size):
            chunk.water[j][i] *= 1.0 - EVAPORATION

    chunk.iteration += 1
    return chunk


def deposit_sediment(chunk, capacity=None):
    """按容量把携带泥沙沉积到高度场；超出容量的部分继续随水携带。"""
    chunk = _as_chunk(chunk)
    size = chunk.size
    if capacity is None:
        capacity = sediment_capacity_align(chunk)
    for j in range(size):
        for i in range(size):
            room = max(0.0, capacity[j][i] - chunk.sediment[j][i])
            delta = min(chunk.sediment[j][i], room) * DEPOSIT_RATE
            chunk.sediment[j][i] -= delta
            chunk.height[j][i] += delta
    return chunk


# ---------------------------------------------------------------------------
# 修复 1：分块迭代同步
# ---------------------------------------------------------------------------

def chunk_iteration_sync(terrain, iterations=None):
    """把所有已加载块推进到同一迭代数（缺多少补多少），消除接缝进度差。"""
    terrain = _as_terrain(terrain)
    target = iterations
    if target is None:
        target = max((c.iteration for c in terrain.chunks.values()), default=0)
    target = max(target, terrain.iteration)
    for key in sorted(terrain.chunks):
        chunk = terrain.chunks[key]
        while chunk.iteration < target:
            erode_chunk(chunk, terrain)
        # 同步过程中始终保持接缝连续
        seam_height_constraint(terrain)
    terrain.iteration = target
    return terrain


# ---------------------------------------------------------------------------
# 修复 4：流量状态持久
# ---------------------------------------------------------------------------

def flow_state_persist(chunk, state=None):
    """序列化/恢复块状态。

    旧实现卸载时只存高度，重新进入后水流从零开始、河床再次淤积。
    这里把高度、水量、泥沙、迭代计数一起持久化；传入 state 则恢复。
    """
    chunk = _as_chunk(chunk)
    if state is None:
        return {
            "cx": chunk.cx,
            "cy": chunk.cy,
            "size": chunk.size,
            "iteration": chunk.iteration,
            "height": [row[:] for row in chunk.height],
            "water": [row[:] for row in chunk.water],
            "sediment": [row[:] for row in chunk.sediment],
        }
    chunk.height = [list(row) for row in state["height"]]
    chunk.water = [list(row) for row in state["water"]]
    chunk.sediment = [list(row) for row in state["sediment"]]
    chunk.iteration = int(state.get("iteration", 0))
    return chunk


# ---------------------------------------------------------------------------
# 修复 6：接缝高度约束
# ---------------------------------------------------------------------------

def _seam_pass(terrain, blend):
    """单趟接缝平均；返回本趟修正的格数与最大接缝残差。"""
    size = terrain.chunk_size
    fixed = 0
    max_diff = 0.0
    for (cx, cy) in sorted(terrain.chunks):
        chunk = terrain.chunks[(cx, cy)]
        east = terrain.chunks.get((cx + 1, cy))
        if east is not None:
            for j in range(size):
                diff = abs(chunk.height[j][size - 1] - east.height[j][0])
                max_diff = max(max_diff, diff)
                if diff > 1e-12:
                    fixed += 1
                avg = chunk.height[j][size - 1] + (east.height[j][0] - chunk.height[j][size - 1]) * blend
                chunk.height[j][size - 1] = avg
                east.height[j][0] = avg
        south = terrain.chunks.get((cx, cy + 1))
        if south is not None:
            for i in range(size):
                diff = abs(chunk.height[size - 1][i] - south.height[0][i])
                max_diff = max(max_diff, diff)
                if diff > 1e-12:
                    fixed += 1
                avg = chunk.height[size - 1][i] + (south.height[0][i] - chunk.height[size - 1][i]) * blend
                chunk.height[size - 1][i] = avg
                south.height[0][i] = avg
    return fixed, max_diff


def seam_height_constraint(terrain, blend=0.5, tol=1e-9, max_passes=64):
    """把相邻已加载块共享边的高度拉到一致（各向平均值靠拢）。

    角点被水平/垂直两个方向的边共享，单趟平均会互相拉扯，
    因此迭代到残差收敛（每趟约按 blend 比例收缩）为止。
    """
    terrain = _as_terrain(terrain)
    total_fixed = 0
    for _ in range(max_passes):
        fixed, max_diff = _seam_pass(terrain, blend)
        total_fixed += fixed
        if max_diff <= tol:
            break
    terrain.seam_fixed = total_fixed
    return terrain


# ---------------------------------------------------------------------------
# 展示 / 校验 / 指标 / 审计 / 确定性
# ---------------------------------------------------------------------------

def present_terrain(terrain):
    """把分块地形拼成一张全局高度图，供渲染/回放使用。"""
    terrain = _as_terrain(terrain)
    size = terrain.chunk_size
    cxs = [c[0] for c in terrain.chunks]
    cys = [c[1] for c in terrain.chunks]
    min_cx, max_cx = min(cxs), max(cxs)
    min_cy, max_cy = min(cys), max(cys)
    width = (max_cx - min_cx + 1) * size
    height = (max_cy - min_cy + 1) * size
    grid = [[0.0] * width for _ in range(height)]
    for (cx, cy), chunk in terrain.chunks.items():
        for j in range(size):
            for i in range(size):
                grid[(cy - min_cy) * size + j][(cx - min_cx) * size + i] = chunk.height[j][i]
    return {"width": width, "height": height, "iteration": terrain.iteration, "grid": grid}


def validate_terrain(terrain, seam_tol=1e-6):
    """校验不变量：迭代同步、接缝连续、无 NaN、水量非负。"""
    terrain = _as_terrain(terrain)
    issues = []
    iterations = {c.iteration for c in terrain.chunks.values()}
    if len(iterations) > 1:
        issues.append(f"iteration_mismatch:{sorted(iterations)}")
    max_seam_diff = 0.0
    size = terrain.chunk_size
    for (cx, cy), chunk in terrain.chunks.items():
        east = terrain.chunks.get((cx + 1, cy))
        if east is not None:
            for j in range(size):
                max_seam_diff = max(max_seam_diff, abs(chunk.height[j][size - 1] - east.height[j][0]))
        south = terrain.chunks.get((cx, cy + 1))
        if south is not None:
            for i in range(size):
                max_seam_diff = max(max_seam_diff, abs(chunk.height[size - 1][i] - south.height[0][i]))
        for j in range(size):
            for i in range(size):
                if math.isnan(chunk.height[j][i]):
                    issues.append(f"nan_height:{cx},{cy},{i},{j}")
                if chunk.water[j][i] < 0:
                    issues.append(f"negative_water:{cx},{cy},{i},{j}")
    if max_seam_diff > seam_tol:
        issues.append(f"seam_discontinuity:{max_seam_diff:.6g}")
    return {"ok": not issues, "issues": issues, "max_seam_diff": max_seam_diff}


def metrics_terrain(terrain):
    """汇总指标：高度范围、总水量、总泥沙、迭代数。"""
    terrain = _as_terrain(terrain)
    heights = [h for c in terrain.chunks.values() for row in c.height for h in row]
    total_water = sum(w for c in terrain.chunks.values() for row in c.water for w in row)
    total_sediment = sum(s for c in terrain.chunks.values() for row in c.sediment for s in row)
    return {
        "chunks": len(terrain.chunks),
        "iteration": terrain.iteration,
        "min_height": min(heights),
        "max_height": max(heights),
        "mean_height": sum(heights) / len(heights),
        "total_water": total_water,
        "total_sediment": total_sediment,
    }


def audit_terrain(terrain):
    """审计报告：列出当前地形存在的问题（无问题则为空列表）。"""
    terrain = _as_terrain(terrain)
    report = validate_terrain(terrain)
    findings = list(report["issues"])
    if not findings:
        findings.append("clean")
    return findings


def determinism_terrain(spec=1):
    """同一雨滴序列烘焙两次，校验河道结果完全一致（可回放）。"""
    def bake():
        t = load_terrain(spec)
        chunk_iteration_sync(t, 2)
        seam_height_constraint(t)
        return {
            key: flow_state_persist(t.chunks[key])
            for key in sorted(t.chunks)
        }

    return bake() == bake()
