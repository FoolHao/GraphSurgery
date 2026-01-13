# surgery_solver.py
from typing import List, Dict, Tuple, Set, Optional
from sympy import Symbol, S, Rational

# 假设 operator.py 和 symbolic_solver.py 在同一路径或父路径
try:
    from .operator import QuantumOperator
except ImportError:
    from operator import QuantumOperator

def initialize_graphs(
    H0_op: QuantumOperator, 
    V_op: QuantumOperator, 
    p_nodes_symbols: List[Symbol],
    q_nodes_symbols: List[Symbol]
) -> Tuple[
    Dict[Symbol, any], 
    QuantumOperator, 
    QuantumOperator
]:
    """
    实现 GraphSurgery 笔记中的 "ConstructInitialGraphs" 。
    
    此函数现在显式接受 P 和 Q 空间，定义了一个 "感兴趣的子空间" (SOI = P U Q)。
    所有在此 SOI 之外的节点和边都将被丢弃。
    
    它直接返回 Vd 和 Vod 的 QuantumOperator (GraphRepresentation) 对象。
    
    Args:
        H0_op: 未扰动的哈密顿量 (假定在当前基底中是对角的)。
        V_op: 微扰哈密顿量。
        p_nodes_symbols: 构成 P (低能) 子空间的基底符号列表。
        q_nodes_symbols: 构成 Q (高能) 子空间的基底符号列表。

    Returns:
        H0_nodes_energy_soi (Dict): {node: energy} H0 的对角能量 (仅限 SOI)。
        Vd_op (QuantumOperator): V 的块对角图算符 (GraphRepresentation)。
        Vod_op (QuantumOperator): V 的块非对角图算符 (GraphRepresentation)。
    """
    
    # 1. 定义“感兴趣的子空间” (SOI)
    p_nodes_set = set(p_nodes_symbols)
    q_nodes_set = set(q_nodes_symbols)
    
    if not p_nodes_set.isdisjoint(q_nodes_set):
        raise ValueError(f"P 空间和 Q 空间必须是不相交的。重叠部分: {p_nodes_set.intersection(q_nodes_set)}")
        
    soi_nodes_set = p_nodes_set.union(q_nodes_set)
    # 新算符的基底将是 P 和 Q 的并集
    soi_basis = list(p_nodes_symbols) + list(q_nodes_symbols)

    # 2. 提取 H0 能量 (仅限 SOI)
    H0_nodes_energy_full, _ = H0_op._rep.get_graph()
    H0_nodes_energy_soi = {
        node: energy for node, energy in H0_nodes_energy_full.items()
        if node in soi_nodes_set
    }

    # 3. 提取 V 的图数据
    V_nodes_energy_full, V_edges_full = V_op._rep.get_graph()
    
    # 4. 初始化 Vd 和 Vod 的组件
    Vd_nodes_energy = {}
    Vd_edges = []
    Vod_edges = []

    # 5. 分类 V 的对角项 (仅限 SOI)
    for node, energy in V_nodes_energy_full.items():
        if node in soi_nodes_set:
            # 对角项总是 Vd 的一部分
            Vd_nodes_energy[node] = energy

    # 6. 分类 V 的非对角项 (仅限 SOI)
    for u, v, w in V_edges_full:
        if w == S.Zero:
            continue
            
        # **核心截取逻辑**：
        # 丢弃任何不完全在 P U Q 空间内的边
        if not (u in soi_nodes_set and v in soi_nodes_set):
            continue
            
        u_is_P = u in p_nodes_set
        v_is_P = v in p_nodes_set

        # 检查是否为同色边
        if u_is_P == v_is_P:
            # P->P 或 Q->Q 边
            Vd_edges.append((u, v, w))
        else:
            # P->Q 或 Q->P 边
            Vod_edges.append((u, v, w))

    # 7. 按您的要求，直接创建 QuantumOperator 对象
    Vd_op = QuantumOperator.from_connections(
        soi_basis, 
        Symbol(f"\\mathcal{{D}}({V_op.name})"), 
        Vd_edges, 
        Vd_nodes_energy
    )
    
    Vod_op = QuantumOperator.from_connections(
        soi_basis, 
        Symbol(f"\\mathcal{{O}}({V_op.name})"), 
        Vod_edges, 
        {} # Vod 是纯非对角的
    )
    
    print("Graph initialization (revised) complete:")
    print(f"  Total Basis considered: {len(soi_basis)} (P: {len(p_nodes_set)}, Q: {len(q_nodes_set)})")
    print(f"  Vd Operator: {len(Vd_op._rep._edges)} edges, {len(Vd_op._rep._self_energies)} nodes")
    print(f"  Vod Operator: {len(Vod_op._rep._edges)} edges")

    return H0_nodes_energy_soi, Vd_op, Vod_op


def compute_L_operator(
    X_op: QuantumOperator, 
    H0_nodes_energy_soi: Dict[Symbol, any],
    small_params: Optional[List[Symbol]] = None,
    order_to_truncate: int = 0
) -> QuantumOperator:
    """
    在图上原生实现 L 超算符，并立即进行阶数截断。
    L(X) = sum_{i,j} <i|O(X)|j> / (E_i - E_j) * |i><j|

    此函数接受一个 QuantumOperator (GraphRepresentation)，并返回
    一个新的 QuantumOperator，代表 L(X)。
    
    Args:
        X_op: 要操作的算符 (例如 initialize_graphs 返回的 Vod_op)。
        H0_nodes_energy_soi: H0 的节点能量字典。
        small_params: 用于截断的小参数列表。
        order_to_truncate: 截断到的目标阶数。

    Returns:
        L_X_op (QuantumOperator): L(X) 图算符 (例如 S1)。
    """
    # 1. 从输入算符获取图数据
    #    我们假设 X_op 是 GraphRepresentation
    _, input_graph_edges = X_op._rep.get_graph()
    
    output_graph_edges = []
    
    for u, v, w in input_graph_edges:
        if w == S.Zero:
            continue

        # 2. 获取能量 E_u (from) 和 E_v (to)
        #    我们使用 initialize_graphs 提供的、已在 SOI 上的能量字典
        E_u = H0_nodes_energy_soi.get(u, S.Zero)
        E_v = H0_nodes_energy_soi.get(v, S.Zero)

        # 3. 计算能量分母 (E_v - E_u)
        energy_denominator = E_v - E_u

        # 4. 检查简并 
        if energy_denominator == S.Zero or energy_denominator == 0:
            raise ValueError(
                f"能量分母为零，无法计算 L 算符！\n"
                f"  边: {u} -> {v}\n"
                f"  E_{u} = {E_u}, E_{v} = {E_v}\n"
                "  这表明 P 和 Q 空间存在简并，SW 变换无效。"
            )

        # 5. 计算新权重并添加新边
        new_weight = w / energy_denominator
        output_graph_edges.append((u, v, new_weight))

    # 6. 构建并返回新的 QuantumOperator
    try:
        new_name = Symbol(f"\\mathcal{{L}}({X_op.name})")
    except Exception:
        new_name = Symbol(f"L({X_op.name})")

    L_X_op = QuantumOperator.from_connections(
        X_op.basis, # S1 使用与 Vod 相同的 SOI 基底
        new_name, 
        output_graph_edges, 
        {} # L(X) 是纯非对角的
    )
    
    # --- 新增：可选的截断 ---
    if small_params:
        L_X_op.truncate_by_order(small_params, order_to_truncate)
        print(f"L-Operator (truncated to order {order_to_truncate}) complete: {len(input_graph_edges)} in -> {len(L_X_op._rep._edges)} out edges")
    else:
        print(f"L-Operator computation complete: {len(input_graph_edges)} input edges -> {len(output_graph_edges)} output edges")
    
    return L_X_op

def _apply_D_projection(
    op: QuantumOperator,
    p_nodes_set: Set[Symbol]
) -> QuantumOperator:
    """
    [图手术 - 辅助函数]
    对一个图算符应用 D 投影。
    D(X) = P0*X*P0 + Q0*X*Q0
    
    在图上的操作为：
    1. 保留所有在 P 或 Q 空间内的节点能量。
    2. 丢弃所有“异色”边 (P->Q 或 Q->P)。
    3. 保留所有“同色”边 (P->P 或 Q->Q)。
    
    Args:
        op: 要投影的输入算符 (GraphRepresentation)。
        p_nodes_set: P 空间节点的集合。

    Returns:
        D_op: 一个新的、只包含块对角组件的图算符。
    """
    # 1. 获取图数据
    nodes_energy, edges = op._rep.get_graph()
    
    # 2. 节点能量已经是 D 的一部分，我们只需确保它们在 P/Q 中
    #    (在我们的流程中，op.basis 已经是 SOI，所以这一步是可选的，
    #     但为了稳健性，我们执行它)
    D_nodes_energy = {
        node: energy for node, energy in nodes_energy.items()
        if (node in p_nodes_set or node not in p_nodes_set) # 简化：所有节点能量都属于D
    }

    # 3. 过滤边，只保留“同色”
    D_edges = []
    for u, v, w in edges:
        if w == S.Zero:
            continue
        
        u_is_P = u in p_nodes_set
        v_is_P = v in p_nodes_set
        
        # 仅当 u 和 v 都是 P，或者 u 和 v 都不是 P (即都在 Q) 时，
        # 它们才是“同色”。
        if u_is_P == v_is_P:
            D_edges.append((u, v, w))
            
    # 4. 创建并返回新的 D 算符
    try:
        new_name = Symbol(f"\\mathcal{{D}}({op.name})")
    except Exception:
        new_name = Symbol(f"D({op.name})")
        
    return QuantumOperator.from_connections(
        op.basis, new_name, D_edges, D_nodes_energy
    )

def compute_D_commutator_graph(
    A_op: QuantumOperator,
    B_op: QuantumOperator,
    p_nodes_set: Set[Symbol],
    small_params: Optional[List[Symbol]] = None,
    order_to_truncate: int = 0
) -> QuantumOperator:
    """
    通过重用 GraphRepresentation 的 __mul__ 和 __sub__ 
    来实现 D([A, B])，并根据需要进行截断。
    
    Args:
        A_op: 代表算符 A 的图算符。
        B_op: 代表算符 B 的图算符。
        p_nodes_set: P 空间节点的集合，用于“着色”。
        small_params (Optional): 用于截断的小参数列表。如果为 None，则不截断。
        order_to_truncate (int): 截断到的目标阶数。

    Returns:
        D_Commutator_op (QuantumOperator): 计算后的块对角交换子。
    """
    
    # 1. [A, B] = A*B - B*A
    #    这里调用了 GraphRepresentation.__mul__ 
    AB_op = A_op * B_op
    BA_op = B_op * A_op

    if small_params:
        AB_op.truncate_by_order(small_params, order_to_truncate)
        BA_op.truncate_by_order(small_params, order_to_truncate)
    
    #    这里调用了 GraphRepresentation.__sub__ 
    Commutator_op = AB_op - BA_op
    Commutator_op.name = Symbol(f"[{A_op.name}, {B_op.name}]")
    
    if small_params:
        # 加/减法不改变阶数，但为保险起见或简化表达式，也可截断
        Commutator_op.truncate_by_order(small_params, order_to_truncate)

    # 2. D([A, B])
    #    调用我们新的辅助函数
    D_Commutator_op = _apply_D_projection(Commutator_op, p_nodes_set)
     
    return D_Commutator_op

def compute_H_eff_2(
    S1_op: QuantumOperator,
    Vod_op: QuantumOperator,
    p_nodes_set: Set[Symbol],
    small_params: Optional[List[Symbol]] = None,
    max_order: int = 2,
) -> QuantumOperator:
    """
    [图手术]
    自动计算二阶有效哈密顿量，并根据需要进行截断。
    H_eff_2 = 1/2 * D([S1, Vod]) 
    
    Args:
        S1_op: 一阶生成元 (来自 compute_L_operator)。
        Vod_op: 块非对角微扰 (来自 initialize_graphs)。
        p_nodes_set: P 空间节点的集合。
        small_params (Optional): 用于截断的小参数列表。

    Returns:
        H_eff_2_op: 二阶修正图算符。
    """
    print("Computing H_eff_2 = 1/2 * D([S1, Vod])...")
    
    # 1. 计算 D([S1, Vod]), S1和Vod都是1阶, 积为2阶
    D_Commutator_op = compute_D_commutator_graph(
        S1_op, Vod_op, p_nodes_set, small_params, order_to_truncate=max_order
    )
    
    # 2. 计算 1/2 * D(...)
    half = Rational(1, 2)
    H_eff_2_op = half * D_Commutator_op
    H_eff_2_op.name = Symbol("H_{eff}^{(2)}")
    
    # 最终截断以清理表达式
    if small_params:
        H_eff_2_op.truncate_by_order(small_params, max_order)
    
    print("H_eff_2 computation complete.")
    return H_eff_2_op

def _apply_O_projection(
    op: QuantumOperator,
    p_nodes_set: Set[Symbol]
) -> QuantumOperator:
    """
    [图手术 - 辅助函数]
    对一个图算符应用 O 投影 。
    丢弃所有“同色”边和所有节点能量。
    """
    # 1. 获取图数据
    _, edges = op._rep.get_graph()
    
    # 2. 节点能量总是 D 的一部分，所以 O 投影中节点能量为空
    O_nodes_energy = {}

    # 3. 过滤边，只保留“异色”
    O_edges = []
    for u, v, w in edges:
        if w == S.Zero: continue
        
        u_is_P = u in p_nodes_set
        v_is_P = v in p_nodes_set
        
        if u_is_P != v_is_P: # P->Q 或 Q->P
            O_edges.append((u, v, w))
            
    # 4. 创建并返回新的 O 算符
    try:
        new_name = Symbol(f"\\mathcal{{O}}({op.name})")
    except Exception:
        new_name = Symbol(f"O({op.name})")
        
    return QuantumOperator.from_connections(
        op.basis, new_name, O_edges, O_nodes_energy
    )


def compute_H_eff_3(
    Vd_op: QuantumOperator,
    Vod_op: QuantumOperator,
    S1_op: QuantumOperator,
    H0_nodes_energy_soi: Dict[Symbol, any],
    p_nodes_set: Set[Symbol],
    small_params: Optional[List[Symbol]] = None,
    max_order: int = 3,
) -> QuantumOperator:
    """
    自动计算三阶有效哈密顿量，并根据需要进行截断。
    H_eff_3 = 1/2 * D([Vod, L(O([Vd, S1]))]) 
    
    这实现了 "嵌套的两步过程" 。
    
    Args:
        Vd_op: 块对角微扰 。
        Vod_op: 块非对角微扰。
        S1_op: 一阶生成元。
        H0_nodes_energy_soi: H0 能量。
        p_nodes_set: P 空间节点的集合。
        small_params (Optional): 用于截断的小参数列表。

    Returns:
        H_eff_3_op: 三阶修正图算符。
    """
    print("Computing H_eff_3 = 1/2 * D([Vod, L(O([Vd, S1]))])...")
    
    # --- 1. 内层手术: X = O([Vd, S1]) ---
    # Vd (1阶) * S1 (1阶) -> 2阶
    print("  Step 1: Computing inner commutator O([Vd, S1])...")
    
    # 1a. 计算 [Vd, S1]
    Commutator_inner_op = Vd_op * S1_op - S1_op * Vd_op
    Commutator_inner_op.name = Symbol(f"[{Vd_op.name}, {S1_op.name}]")
    if small_params:
        Commutator_inner_op.truncate_by_order(small_params, max_order)

    # 1b. 提取 O([Vd, S1])
    X_od_op = _apply_O_projection(Commutator_inner_op, p_nodes_set)
    
    # --- 2. L 算符: Y = L(X) ---
    print("  Step 2: Computing L(...) operator...")
    Y_op = compute_L_operator(
        X_od_op, H0_nodes_energy_soi, small_params, order_to_truncate=max_order
    )
    Y_op.name = Symbol(f"\\mathcal{{L}}(\\mathcal{{O}}([{Vd_op.name}, {S1_op.name}]))")
    
    # --- 3. 外层手术: Z = D([Vod, Y]) ---
    # Vod (1阶) * Y (2阶) -> 3阶
    print("  Step 3: Computing outer commutator D([Vod, Y])...")
    D_Commutator_outer_op = compute_D_commutator_graph(
        Vod_op, Y_op, p_nodes_set, small_params, order_to_truncate=max_order
    )
    
    # --- 4. 应用 1/2 因子 ---
    print("  Step 4: Applying 1/2 prefactor...")
    half = Rational(1, 2)
    H_eff_3_op = half * D_Commutator_outer_op
    H_eff_3_op.name = Symbol("H_{eff}^{(3)}")
    
    # 最终截断
    if small_params:
        H_eff_3_op.truncate_by_order(small_params, max_order)
    
    print("H_eff_3 computation complete.")
    return H_eff_3_op


def _apply_P_projection(
    op: QuantumOperator,
    p_nodes_set: Set[Symbol]
) -> QuantumOperator:
    """[辅助] P 投影: 只保留 P->P 边和 P 节点"""
    nodes_energy, edges = op._rep.get_graph()
    
    P_nodes_energy = {
        node: energy for node, energy in nodes_energy.items()
        if node in p_nodes_set
    }
    P_edges = []
    for u, v, w in edges:
        if w == S.Zero: continue
        if u in p_nodes_set and v in p_nodes_set:
            P_edges.append((u, v, w))
            
    try:
        new_name = Symbol(f"P_0 {op.name} P_0")
    except Exception:
        new_name = Symbol(f"P0*{op.name}*P0")
        
    P_op = QuantumOperator.from_connections(
        op.basis, new_name, P_edges, P_nodes_energy
    )
    return P_op

def _apply_Q_projection(
    op: QuantumOperator,
    q_nodes_set: Set[Symbol]
) -> QuantumOperator:
    """[辅助] Q 投影: 只保留 Q->Q 边和 Q 节点"""
    nodes_energy, edges = op._rep.get_graph()
    
    Q_nodes_energy = {
        node: energy for node, energy in nodes_energy.items()
        if node in q_nodes_set
    }
    Q_edges = []
    for u, v, w in edges:
        if w == S.Zero: continue
        if u in q_nodes_set and v in q_nodes_set:
            Q_edges.append((u, v, w))
            
    try:
        new_name = Symbol(f"Q_0 {op.name} Q_0")
    except Exception:
        new_name = Symbol(f"Q0*{op.name}*Q0")
        
    Q_op = QuantumOperator.from_connections(
        op.basis, new_name, Q_edges, Q_nodes_energy
    )
    return Q_op


def compute_effective_hamiltonian_graph(
    H0_op: QuantumOperator, 
    V_op: QuantumOperator, 
    p_nodes_symbols: List[Symbol],
    q_nodes_symbols: List[Symbol],
    max_order: int = 3,
    small_params: Optional[List[Symbol]] = None
) -> Tuple[QuantumOperator, QuantumOperator, QuantumOperator]:
    """
    封装了完整的图手术 SW 变换流程，并可选择性地进行自动阶数截断。
    
    它镜像 symbolic_solver.compute_effective_hamiltonian 的功能，
    但完全在 GraphRepresentation 上运行。
    
    Args:
        H0_op: 未扰动的哈密顿量 (必须在 GraphRepresentation)。
        V_op: 微扰哈密顿量 (必须在 GraphRepresentation)。
        p_nodes_symbols: P (低能) 子空间。
        q_nodes_symbols: Q (高能) 子空间。
        max_order: 计算的最高阶数。
        small_params (Optional): 用于截断的小参数列表。如果为 None，则不进行截断。

    Returns:
        Hp_eff (QuantumOperator): P 空间上的总有效哈密顿量。
        Hq_eff (QuantumOperator): Q 空间上的总有效哈密顿量。
        H_eff (QuantumOperator): P 和 Q 空间的总和。
    """
    if small_params:
        print(f"=== 开始图手术 SW 变换 (最高阶: {max_order}, 截断参数: {small_params}) ===")
    else:
        print(f"=== 开始图手术 SW 变换 (最高阶: {max_order}, 无截断) ===")
    
    p_nodes_set = set(p_nodes_symbols)
    q_nodes_set = set(q_nodes_symbols)
    
    # 确保输入算符是图表示
    H0_op.switch_to_graph_representation()
    V_op.switch_to_graph_representation()

    if small_params:
        V_op.truncate_by_order(small_params, max_order)

    H0_nodes_soi, Vd_op, Vod_op = initialize_graphs(
        H0_op, V_op, p_nodes_symbols, q_nodes_symbols
    )
    
    # --- 计算 H_eff_0 和 H_eff_1 ---
    H_eff_0_op = QuantumOperator.from_connections(
        Vd_op.basis, Symbol("H_{eff}^{(0)}"), [], H0_nodes_soi
    )
    H_eff_0_op.switch_to_graph_representation()
    
    H_eff_1_op = Vd_op
    H_eff_1_op.name = Symbol("H_{eff}^{(1)}")
    
    # 初始化总和
    H_eff_total = H_eff_0_op + H_eff_1_op
    if small_params:
        H_eff_total.truncate_by_order(small_params, max_order)

    # --- 迭代计算高阶修正 ---
    if max_order >= 2:
        # 计算 S1 (1阶)
        S1_op = compute_L_operator(Vod_op, H0_nodes_soi, small_params, order_to_truncate=max_order)
        
        # 计算 H_eff_2 (2阶)
        H_eff_2_op = compute_H_eff_2(S1_op, Vod_op, p_nodes_set, small_params, max_order)
        
        H_eff_total = H_eff_total + H_eff_2_op
        if small_params:
            H_eff_total.truncate_by_order(small_params, max_order)
    
    if max_order >= 3:
        if 'S1_op' not in locals(): 
            raise ValueError("计算 3 阶修正需要 S1 (必须先算 2 阶)。")
            
        H_eff_3_op = compute_H_eff_3(
            Vd_op, Vod_op, S1_op, H0_nodes_soi, p_nodes_set, small_params, max_order
        )
        
        H_eff_total = H_eff_total + H_eff_3_op
        if small_params:
            H_eff_total.truncate_by_order(small_params, max_order)

    if max_order > 3:
        print(f"警告: 当前实现只支持到 3 阶，请求的阶数 {max_order} 更高。")

    H_eff_total.name = Symbol(f"H_{{eff}}^{{(0->{max_order})}}")
    print("--- 图手术 SW 变换完成 ---")
    
    # --- 分离 P 和 Q 空间 ---
    Hp_eff = _apply_P_projection(H_eff_total, p_nodes_set)
    Hq_eff = _apply_Q_projection(H_eff_total, p_nodes_set)
    
    return Hp_eff, Hq_eff, H_eff_total


def get_subgraph(
    operator: QuantumOperator,
    subspace_basis: List[Symbol]
) -> Tuple[QuantumOperator, QuantumOperator]:
    """
    将一个算符投影到由 `subspace_basis` 定义的子空间上，
    然后将其分解为对角部分 (H0') 和非对角部分 (V')。
    
    Args:
        operator (QuantumOperator): 输入的算符，应为 GraphRepresentation。
        subspace_basis (List[Symbol]): 定义了感兴趣的子空间的基底符号列表。
    
    Returns:
        Tuple[QuantumOperator, QuantumOperator]: 一个元组，包含新的对角算符 (H0_prime)
                                         和新的非对角算符 (V_prime)。
    """
    print(f"Projecting operator '{operator.name}' onto a subspace of dimension {len(subspace_basis)}...")
    
    # 1. 确保算符是图表示
    operator.switch_to_graph_representation()
    
    # 2. 获取完整算符的图组件
    full_self_energies, full_edges = operator._rep.get_graph() 
    subspace_set = set(subspace_basis)
    
    # 3. 将自能量（节点）投影到子空间
    projected_self_energies = {
        node: energy for node, energy in full_self_energies.items()
        if node in subspace_set
    }
    
    # 4. 将边投影到子空间
    projected_edges = [
        (u, v, w) for u, v, w in full_edges
        if u in subspace_set and v in subspace_set
    ]
    
    # 5. 将投影后的图分解为对角和非对角部分
    # 对角部分 (H0') 包含投影图的自能量
    h0_prime_self_energies = projected_self_energies
    
    # 非对角部分 (V') 包含投影图的边
    v_prime_edges = projected_edges
    
    # 6. 在子空间内构建新算符
    H0_prime = QuantumOperator.from_connections(
        basis_symbols=subspace_basis,
        name=Symbol(f"H0_sub"),
        self_energies=h0_prime_self_energies,
        edges=[],
    )
    
    V_prime = QuantumOperator.from_connections(
        basis_symbols=subspace_basis,
        name=Symbol(f"V_sub"),
        self_energies={}, # V' 在此分解下是纯非对角的
        edges=v_prime_edges,
    )
    
    print("Projection and decomposition complete.")
    print(f"  New H0': {len(H0_prime._rep._self_energies)} nodes")
    print(f"  New V': {len(V_prime._rep._edges)} edges")
    
    return H0_prime, V_prime