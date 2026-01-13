# operator.py
import numbers
import json
import webbrowser
import os
from typing import List, Optional, Tuple, Dict, Any
from abc import ABC, abstractmethod

from sympy import (
    Matrix, zeros, eye, Symbol, latex, Add, Mul, S, series,
    init_printing, pprint, Dummy
)
from IPython.display import display, Markdown
import sympy

# 为了更好的显示效果
init_printing(use_unicode=True)


class OperatorRepresentation(ABC):
    """
    Abstract base class for different internal representations of a QuantumOperator.
    """
    def __init__(self, basis: List[Symbol]):
        self.basis = basis
        self.dim = len(basis)

    @abstractmethod
    def get_matrix(self) -> Matrix:
        """Return the sympy.Matrix representation."""
        pass

    @abstractmethod
    def get_graph(self) -> Tuple[Dict, List]:
        """Return the graph (nodes, edges) representation."""
        pass

    @abstractmethod
    def __add__(self, other: 'OperatorRepresentation'):
        pass

    @abstractmethod
    def __sub__(self, other: 'OperatorRepresentation'):
        pass

    @abstractmethod
    def __mul__(self, other):
        pass
    
    @abstractmethod
    def __rmul__(self, other):
        pass

    @abstractmethod
    def truncate_by_order(self, small_params: list, max_order: int):
        pass

    @abstractmethod
    def reorder_representation(self, new_order_of_basis_symbols: List[Symbol]):
        pass


class MatrixRepresentation(OperatorRepresentation):
    """
    A representation based on a sympy.Matrix. Ideal for symbolic calculations.
    """
    def __init__(self, matrix: Matrix, basis: List[Symbol]):
        super().__init__(basis)
        if not matrix.rows == self.dim or not matrix.cols == self.dim:
            raise ValueError("Matrix dimension must match the number of basis symbols.")
        self._matrix = matrix

    def get_matrix(self) -> Matrix:
        return self._matrix

    def get_graph(self) -> Tuple[Dict[Symbol, Any], List[Tuple[Symbol, Symbol, Any]]]:
        """Lazily converts the matrix to a graph representation."""
        self_energies = {self.basis[i]: self._matrix[i, i] for i in range(self.dim)}
        edges = []
        for r in range(self.dim):
            for c in range(self.dim):
                if r != c and self._matrix[r, c] != 0:
                    # Matrix element M[r,c] represents edge from c to r with weight M[r,c]
                    # But we want edges as (from, to, weight), so it should be (c, r, M[r,c])
                    # NO! Actually M[r,c] represents edge from r to c!
                    # Because in from_connections: edge (from, to, w) -> M[to][from] = w
                    # So M[r,c] means edge from c to r, which means (c, r, M[r,c]) is CORRECT
                    # Wait, let me think again...
                    # If edge (from, to, w) sets M[to][from] = w
                    # Then M[r][c] was set by edge (c, r, w)
                    # So the edge is (c, r, M[r][c])
                    edges.append((self.basis[c], self.basis[r], self._matrix[r, c]))
        return self_energies, edges

    def __add__(self, other: OperatorRepresentation):
        # Addition is always done at the matrix level for simplicity and correctness.
        other_matrix = other.get_matrix()
        if self.basis != other.basis:
             raise ValueError("Bases must be consistent for addition.")
        return MatrixRepresentation(self._matrix + other_matrix, self.basis)

    def __sub__(self, other: OperatorRepresentation):
        other_matrix = other.get_matrix()
        if self.basis != other.basis:
             raise ValueError("Bases must be consistent for subtraction.")
        return MatrixRepresentation(self._matrix - other_matrix, self.basis)

    def __mul__(self, other):
        if isinstance(other, OperatorRepresentation):
            other_matrix = other.get_matrix()
            if self.basis != other.basis:
                raise ValueError("Bases must be consistent for multiplication.")
            return MatrixRepresentation(self._matrix * other_matrix, self.basis)
        elif isinstance(other, (numbers.Number, Symbol, Add, Mul)):
            return MatrixRepresentation(self._matrix * other, self.basis)
        return NotImplemented

    def __rmul__(self, other):
        if isinstance(other, (numbers.Number, Symbol, Add, Mul)):
            return MatrixRepresentation(other * self._matrix, self.basis)
        return NotImplemented

    def truncate_by_order(self, small_params: list, max_order: int):
        epsilon = Dummy('__eps_pert__')
        subs_to_epsilon = {param: epsilon * param for param in small_params}
        def process_element(element_expr):
            if element_expr == S.Zero: return S.Zero
            if not hasattr(element_expr, 'subs'): return element_expr
            expr_with_epsilon = element_expr.subs(subs_to_epsilon)
            series_expr = series(expr_with_epsilon, x=epsilon, x0=0, n=max_order + 1)
            truncated_expr = series_expr.removeO().subs(epsilon, 1)
            return truncated_expr
        
        new_matrix = self._matrix.applyfunc(process_element)
        self._matrix = new_matrix

    def reorder_representation(self, new_order: List[Symbol]):
        # This is a complex operation that requires permuting the matrix
        # and updating the basis. It's better handled by creating a new object.
        perm_matrix = self._matrix.permute(new_order, self.basis)
        self.basis = new_order
        self._matrix = perm_matrix


class GraphRepresentation(OperatorRepresentation):
    """
    A representation based on nodes and edges. Ideal for graph algorithms.
    """
    def __init__(self, basis: List[Symbol], self_energies: Dict[Symbol, Any], edges: List[Tuple[Symbol, Symbol, Any]]):
        super().__init__(basis)
        self._self_energies = self_energies
        self._edges = edges

    def get_matrix(self) -> Matrix:
        """Lazily converts the graph to a matrix representation."""
        mat = zeros(self.dim, self.dim)
        basis_map = {symbol: i for i, symbol in enumerate(self.basis)}
        
        # Set diagonal elements from self-energies
        for basis_sym, energy in self._self_energies.items():
            if basis_sym in basis_map:
                idx = basis_map[basis_sym]
                mat[idx, idx] = energy
        
        # Set off-diagonal elements from edges
        for from_node, to_node, weight in self._edges:
            if from_node in basis_map and to_node in basis_map:
                # Edge u -> v with weight w corresponds to matrix element M_vu = w
                c = basis_map[from_node]
                r = basis_map[to_node]
                mat[r, c] += weight
        return mat

    def get_graph(self) -> Tuple[Dict, List]:
        return self._self_energies, self._edges

    def __add__(self, other: OperatorRepresentation):
        """
        直接在图表示上进行加法操作。
        两个图的自能量和边权重对应相加。
        """
        if self.basis != other.basis:
            raise ValueError("Bases must be consistent for addition.")

        # 如果other是MatrixRepresentation，先转换为图
        if isinstance(other, MatrixRepresentation):
            other_self_energies, other_edges = other.get_graph()
        elif isinstance(other, GraphRepresentation):
            other_self_energies = other._self_energies
            other_edges = other._edges
        else:
            raise TypeError(f"Unsupported type for addition: {type(other)}")

        # 合并自能量（节点权重）
        new_self_energies = {}
        all_nodes = set(self._self_energies.keys()) | set(other_self_energies.keys())
        for node in all_nodes:
            self_energy = self._self_energies.get(node, S.Zero)
            other_energy = other_self_energies.get(node, S.Zero)
            sum_energy = self_energy + other_energy
            if sum_energy != S.Zero:
                new_self_energies[node] = sum_energy

        # 合并边权重
        # 使用字典来存储边，键为(from, to)，值为权重
        edge_dict = {}

        # 添加self的边
        for u, v, w in self._edges:
            edge_dict[(u, v)] = edge_dict.get((u, v), S.Zero) + w

        # 添加other的边
        for u, v, w in other_edges:
            edge_dict[(u, v)] = edge_dict.get((u, v), S.Zero) + w

        # 转换回边列表，过滤掉权重为0的边
        new_edges = []
        for (u, v), w in edge_dict.items():
            if w != S.Zero:
                new_edges.append((u, v, w))

        return GraphRepresentation(self.basis, new_self_energies, new_edges)

    def __sub__(self, other: OperatorRepresentation):
        """
        直接在图表示上进行减法操作。
        两个图的自能量和边权重对应相减。
        """
        if self.basis != other.basis:
            raise ValueError("Bases must be consistent for subtraction.")

        # 如果other是MatrixRepresentation，先转换为图
        if isinstance(other, MatrixRepresentation):
            other_self_energies, other_edges = other.get_graph()
        elif isinstance(other, GraphRepresentation):
            other_self_energies = other._self_energies
            other_edges = other._edges
        else:
            raise TypeError(f"Unsupported type for subtraction: {type(other)}")

        # 合并自能量（节点权重），执行减法
        new_self_energies = {}
        all_nodes = set(self._self_energies.keys()) | set(other_self_energies.keys())
        for node in all_nodes:
            self_energy = self._self_energies.get(node, S.Zero)
            other_energy = other_self_energies.get(node, S.Zero)
            diff_energy = self_energy - other_energy
            if diff_energy != S.Zero:
                new_self_energies[node] = diff_energy

        # 合并边权重，执行减法
        edge_dict = {}

        # 添加self的边
        for u, v, w in self._edges:
            edge_dict[(u, v)] = edge_dict.get((u, v), S.Zero) + w

        # 减去other的边
        for u, v, w in other_edges:
            edge_dict[(u, v)] = edge_dict.get((u, v), S.Zero) - w

        # 转换回边列表，过滤掉权重为0的边
        new_edges = []
        for (u, v), w in edge_dict.items():
            if w != S.Zero:
                new_edges.append((u, v, w))

        return GraphRepresentation(self.basis, new_self_energies, new_edges)
    
    def _scalar_multiply(self, scalar):
        """
        私有辅助方法：执行标量乘法。
        标量乘到所有节点自能量和边权重上。
        """
        # 对自能量进行标量乘法
        new_self_energies = {}
        for node, energy in self._self_energies.items():
            new_energy = scalar * energy
            if new_energy != S.Zero:
                new_self_energies[node] = new_energy

        # 对边权重进行标量乘法
        new_edges = []
        for u, v, w in self._edges:
            new_weight = scalar * w
            if new_weight != S.Zero:
                new_edges.append((u, v, new_weight))

        return GraphRepresentation(self.basis, new_self_energies, new_edges)

    def __mul__(self, other):
        """
        - 标量乘法：调用 _scalar_multiply 辅助方法。
        - 算符乘法：在图层面实现稀疏乘法 (C = A * B)。
        """
        if isinstance(other, (numbers.Number, Symbol, Add, Mul)):
            # 标量乘法：调用辅助函数
            return self._scalar_multiply(other)

        elif isinstance(other, OperatorRepresentation):
            # 算符乘法 (A * B)，其中 A=self, B=other
            if self.basis != other.basis:
                raise ValueError("Bases must be consistent for multiplication.")

            # --- 1. 获取 A 和 B 的图数据 ---
            if isinstance(other, MatrixRepresentation):
                B_energies, B_edges = other.get_graph()
            else:
                B_energies, B_edges = other._self_energies, other._edges

            A_energies, A_edges = self._self_energies, self._edges

            # --- 2. 初始化新图的组件 ---
            new_self_energies = {}
            new_edges_dict = {}  # 使用字典累加 C_ij

            # --- 3. 情况 (b): 能量 * 能量 ---
            # C_ii = A_ii * B_ii + ...
            for node in self.basis:
                e_A = A_energies.get(node, S.Zero)
                e_B = B_energies.get(node, S.Zero)
                product = e_A * e_B
                if product != S.Zero:
                    new_self_energies[node] = product

            # --- 4. 情况 (a): 边 * 边 (2 步路径) ---
            # C_ij = sum_{k != i,j} A_ik * B_kj (路径: j -> k (in B) -> i (in A))
            
            # 优化：构建 A (self) 的出边邻接表 {k: {i: w_A, ...}}
            A_outgoing = {}
            for k, i, w_A in A_edges:
                if k not in A_outgoing:
                    A_outgoing[k] = {}
                A_outgoing[k][i] = A_outgoing[k].get(i, S.Zero) + w_A
            
            # 遍历 B (other) 的所有边 (j -> k)
            for j, k, w_B in B_edges:
                # 寻找所有从 k 出发的 A 边 (k -> i)
                if k in A_outgoing:
                    for i, w_A in A_outgoing[k].items():
                        # 找到路径 j -> k -> i
                        path_weight = w_A * w_B
                        # 累加到新边 (j -> i) 的权重上
                        new_edges_dict[(j, i)] = new_edges_dict.get((j, i), S.Zero) + path_weight

            
            # 情况 (c): A-能量 * B-边 (k = i)
            # C_ij = A_ii * B_ij
            # 路径: j -> i (in B) * E_i (in A)
            for j, i, w_B in B_edges:
                e_A = A_energies.get(i, S.Zero) # 获取目标节点 i 在 A 中的能量
                if e_A != S.Zero:
                    path_weight = e_A * w_B
                    new_edges_dict[(j, i)] = new_edges_dict.get((j, i), S.Zero) + path_weight
            
            # 情况 (d): A-边 * B-能量 (k = j)
            # C_ij = A_ij * B_jj
            # 路径: j -> i (in A) * E_j (in B)
            for j, i, w_A in A_edges:
                e_B = B_energies.get(j, S.Zero) # 获取起始节点 j 在 B 中的能量
                if e_B != S.Zero:
                    path_weight = w_A * e_B
                    new_edges_dict[(j, i)] = new_edges_dict.get((j, i), S.Zero) + path_weight

            # --- 5. 合并路径和对角线 ---
            final_new_edges = []
            for (j, i), weight in new_edges_dict.items():
                if weight == S.Zero:
                    continue
                
                if i == j:
                    # 这是 2 步环路 (j -> k -> j) 或 1 步环路 (j -> j)，
                    # 贡献到自能量
                    new_self_energies[i] = new_self_energies.get(i, S.Zero) + weight
                else:
                    # 这是常规边 (j -> i)
                    final_new_edges.append((j, i, weight))
            
            # 清理零值的自能量
            final_self_energies = {
                node: E for node, E in new_self_energies.items() if E != S.Zero
            }

            return GraphRepresentation(self.basis, final_self_energies, final_new_edges)
        
        return NotImplemented
    
    def __rmul__(self, other):
        """
        直接在图表示上进行标量乘法操作。
        """
        if isinstance(other, (numbers.Number, Symbol, Add, Mul)):
            # 标量乘法：调用辅助函数
            return self._scalar_multiply(other)
        return NotImplemented

    def truncate_by_order(self, small_params: list, max_order: int):
        """
        直接在图的节点能量 (self_energies) 和边权重 (edges) 上
        执行符号截断，保持图的稀疏性。
        """
        
        # 1. 定义核心符号处理函数
        # (与 MatrixRepresentation.truncate_by_order 中的逻辑相同)
        epsilon = Dummy('__eps_pert__')
        subs_to_epsilon = {param: epsilon * param for param in small_params}

        def process_element(element_expr):
            if element_expr == S.Zero: 
                return S.Zero
            if not hasattr(element_expr, 'subs'): 
                return element_expr
            
            # 替换小参数
            expr_with_epsilon = element_expr.subs(subs_to_epsilon)
            
            # 按 epsilon 展开级数
            series_expr = series(expr_with_epsilon, x=epsilon, x0=0, n=max_order + 1)
            
            # 移除 O() 项并替换回 epsilon = 1
            truncated_expr = series_expr.removeO().subs(epsilon, 1)
            
            # 展开表达式以简化，例如 (g+delta*g) -> g+delta*g
            return truncated_expr.expand()

        # 2. 截断“自能量”（节点）
        # 我们将创建一个新的字典，只保留那些截断后非零的能量
        new_self_energies = {}
        for node, energy in self._self_energies.items():
            truncated_energy = process_element(energy)
            if truncated_energy != S.Zero: # 关键：保持稀疏性
                new_self_energies[node] = truncated_energy
        
        # 3. 截断“边”
        # 我们将创建一个新的列表，只保留那些截断后权重非零的边
        new_edges = []
        for u, v, weight in self._edges:
            truncated_weight = process_element(weight)
            if truncated_weight != S.Zero: # 关键：保持稀疏性
                new_edges.append((u, v, truncated_weight))

        # 4. 用截断后的稀疏数据替换旧数据
        self._self_energies = new_self_energies
        self._edges = new_edges

    def reorder_representation(self, new_order: List[Symbol]):
        self.basis = new_order
        # In a full implementation, we might not need to do anything if
        # the graph structure itself is basis-independent.


class QuantumOperator:
    """
    A wrapper class for a quantum operator. It delegates operations to an
    internal representation (either symbolic/matrix or graph-based).
    """
    def __init__(self, representation: OperatorRepresentation, name: Any):
        self._rep = representation
        self.name = name

    @classmethod
    def from_matrix(cls, matrix_representation: Matrix, basis_symbols: List[Symbol], name: Any):
        """Creates a QuantumOperator from a SymPy Matrix."""
        rep = MatrixRepresentation(matrix_representation, basis_symbols)
        return cls(rep, name)

    @classmethod
    def from_connections(
        cls, 
        basis_symbols: List[Symbol], 
        name: Any, 
        edges: List[Tuple[Symbol, Symbol, Any]], 
        self_energies: Optional[Dict[Symbol, Any]] = None
    ):
        """
        Creates a QuantumOperator from a list of connections (edges) and self-energies.

        Args:
            basis_symbols: A list of all basis symbols, defining the Hilbert space.
            name: The name of the operator.
            edges: A list of tuples `(from_node, to_node, weight)`, where each tuple
                   represents a directed edge with its corresponding weight.
            self_energies: An optional dictionary mapping basis symbols to their
                           self-energy (diagonal term). If a basis symbol is not
                           in the dictionary, its energy is assumed to be zero.
        """
        energies = self_energies if self_energies is not None else {}
        rep = GraphRepresentation(basis_symbols, energies, edges)
        return cls(rep, name)

    @classmethod
    def from_networkx(cls, graph, name: Any):
        """
        Creates a QuantumOperator from a networkx.DiGraph object.
        
        Convention:
        - Nodes of the graph become the basis symbols.
        - Node attribute 'energy' is used for self-energy (diagonal elements).
        - Edge attribute 'weight' is used for connection strength (off-diagonal elements).
        - An edge u -> v with weight w corresponds to the matrix element M_vu = w.

        Args:
            graph (networkx.DiGraph): The graph object.
            name: The name of the operator.
        """
        try:
            import networkx as nx
        except ImportError:
            raise ImportError("networkx must be installed to use from_networkx. Please run 'pip install networkx'.")

        if not isinstance(graph, nx.DiGraph):
            raise TypeError("Input graph must be a networkx.DiGraph.")

        basis_symbols = list(graph.nodes())
        
        self_energies = {
            node: data.get('energy', S.Zero) 
            for node, data in graph.nodes(data=True)
        }
        
        edges = [
            (u, v, data.get('weight', S.Zero)) 
            for u, v, data in graph.edges(data=True)
        ]

        rep = GraphRepresentation(basis_symbols, self_energies, edges)
        return cls(rep, name)

    @property
    def basis(self) -> List[Symbol]:
        return self._rep.basis

    @property
    def dim(self) -> int:
        return self._rep.dim

    @property
    def matrix(self) -> Matrix:
        """Lazily gets the SymPy Matrix representation."""
        return self._rep.get_matrix()

    def __repr__(self):
        try:
            get_ipython()
            self.display()
        except NameError:
            self.display_text()
        return f"QuantumOperator(name='{self.name}', dim={self.dim})"

    @property
    def name(self) -> Any:
        return self._name

    @name.setter
    def name(self, new_name_expr: Any):
        if isinstance(new_name_expr, (numbers.Number, Symbol, Add, Mul)):
            self._name = new_name_expr
        else:
            self._name = Symbol(str(new_name_expr), commutative=False)

    def __add__(self, other):
        if not isinstance(other, QuantumOperator): return NotImplemented
        new_rep = self._rep + other._rep
        return QuantumOperator(new_rep, self.name + other.name)

    def __sub__(self, other):
        if not isinstance(other, QuantumOperator): return NotImplemented
        new_rep = self._rep - other._rep
        return QuantumOperator(new_rep, self.name - other.name)

    def __mul__(self, other):
        if isinstance(other, QuantumOperator):
            new_rep = self._rep * other._rep
            return QuantumOperator(new_rep, self.name * other.name)
        elif isinstance(other, (numbers.Number, Symbol, Add, Mul)):
            new_rep = self._rep * other
            return QuantumOperator(new_rep, other * self.name)
        return NotImplemented

    def __rmul__(self, other):
        if isinstance(other, (numbers.Number, Symbol, Add, Mul)):
            new_rep = self._rep.__rmul__(other)
            return QuantumOperator(new_rep, other * self.name)
        return NotImplemented

    def truncate_by_order(self, small_params: list, max_order: int):
        self._rep.truncate_by_order(small_params, max_order)

    def reorder_representation(self, new_order_of_basis_symbols: List[Symbol]):
        self._rep.reorder_representation(new_order_of_basis_symbols)

    def switch_to_matrix_representation(self):
        """
        显式将内部存储切换为 MatrixRepresentation。
        
        如果当前已经是 MatrixRepresentation，此操作不执行任何操作。
        这对于即将进行大量符号矩阵运算（如乘法、求逆）前
        进行优化非常有用。
        """
        # 1. 检查是否已经是目标类型
        if isinstance(self._rep, MatrixRepresentation):
            print("Internal representation is already MatrixRepresentation.")
            return

        # 2. 从当前表示法获取矩阵数据
        #    (如果当前是 GraphRepresentation，这将触发一次 get_matrix() 调用)
        current_matrix = self._rep.get_matrix()
        
        # 3. 创建新的 MatrixRepresentation 并替换旧的 _rep
        self._rep = MatrixRepresentation(current_matrix, self.basis)
        print("Switched internal representation to MatrixRepresentation.")


    def switch_to_graph_representation(self):
        """
        显式将内部存储切换为 GraphRepresentation。
        
        如果当前已经是 GraphRepresentation，此操作不执行任何操作。
        这对于即将进行图算法、可视化或稀疏运算（如加法）前
        进行优化非常有用。
        """
        # 1. 检查是否已经是目标类型
        if isinstance(self._rep, GraphRepresentation):
            print("Internal representation is already GraphRepresentation.")
            return
            
        # 2. 从当前表示法获取图数据
        #    (如果当前是 MatrixRepresentation，这将触发一次 get_graph() 调用)
        self_energies, edges = self._rep.get_graph()
        
        # 3. 创建新的 GraphRepresentation 并替换旧的 _rep
        self._rep = GraphRepresentation(self.basis, self_energies, edges)
        print("Switched internal representation to GraphRepresentation.")

    def display_text(self):
        print(f"Operator: {self.name}")
        print("Basis: ", [str(s) for s in self.basis])
        pprint(self.matrix)

    def to_markdown(self, name_override=None):
        op_name_md = name_override if name_override else f"${latex(self.name)}$"
        basis_md = ", ".join([f"`{str(s)}`" for s in self.basis])
        matrix_latex = latex(self.matrix)
        md_string = f"**Operator:** {op_name_md}\n\n"
        md_string += f"**Basis:** [{basis_md}]\n\n"
        md_string += f"**Matrix Representation :**\n\n$$\n{matrix_latex}\n$$"
        return md_string

    def display(self, use_markdown=True, name_override=None):
        if use_markdown:
            try:
                md_output = self.to_markdown(name_override=name_override)
                display(Markdown(md_output))
                return
            except NameError:
                print("(Markdown display unavailable, falling back to text.)")
        
        original_name = self.name
        if name_override:
            self.name = Symbol(name_override, commutative=False)
        self.display_text()
        if name_override:
            self.name = original_name



    def draw(self, filename: Optional[str]=None, show_in_browser: bool = True):
        """
        Draws the operator graph to a self-contained HTML file for interactive
        visualization using the Vis.js library.

        This method generates a professional-quality, interactive graph with a
        physics-based layout and curved edges for reciprocal connections.

        Args:
            filename (str): The name of the HTML file to generate. If None,
                          generates a default name and saves to temp/ folder.
            show_in_browser (bool): If True, automatically opens the generated
                                    file in the default web browser.
        """
        self_energies, edges_data = self._rep.get_graph()

        if filename is None:
            # 获取graph_surgery包的安装位置，向上两级到达项目根目录
            import graph_surgery
            package_dir = os.path.dirname(graph_surgery.__file__)
            project_root = os.path.dirname(os.path.dirname(package_dir))

            # Create temp directory in project root if it doesn't exist
            temp_dir = os.path.join(project_root, 'temp')
            os.makedirs(temp_dir, exist_ok=True)
            # 清理文件名，移除Windows不允许的字符
            safe_name = str(self.name)
            # 替换Windows文件名中的非法字符
            for char in ['<', '>', ':', '"', '/', '\\', '|', '?', '*']:
                safe_name = safe_name.replace(char, '_')
            filename = os.path.join(temp_dir, f"QuantumOperator_{safe_name}_graph.html")

        # 1. Convert graph data to Vis.js JSON format
        nodes = []
        for i, node_symbol in enumerate(self.basis):
            energy = self_energies.get(node_symbol, S.Zero)

            # Store LaTeX expressions for later rendering
            basis_latex = latex(node_symbol)
            energy_latex = latex(energy) if energy != S.Zero else None

            nodes.append({
                "id": i,
                "basis_latex": basis_latex,
                "energy_latex": energy_latex,
                "basis_str": str(node_symbol),
                "energy_str": str(energy),
                "shape": "box",  # Use box shape for better text display
                "color": {
                    "background": "#f0f8ff" if energy != S.Zero else "#ffffff",
                    "border": "#2196F3" if energy != S.Zero else "#97C2FC",
                    "highlight": {
                        "background": "#cce5ff",
                        "border": "#1976D2"
                    }
                },
                "margin": 15
            })
        
        basis_map = {symbol: i for i, symbol in enumerate(self.basis)}
        edges = []

        # 定义自适应长度的参数
        BASE_SPRING_LENGTH = 150  # 增加基础边长
        MIN_LATEX_LENGTH = 20     # 短标签不增加额外长度
        SCALING_FACTOR = 1.5        # 每超过MIN_LATEX_LENGTH一个字符，边长增加一定的比例

        # --- 【新】第一步：遍历所有边，找到所需的最大长度 ---
        max_dynamic_length = BASE_SPRING_LENGTH
        for u, v, w in edges_data:
            if w != 0:
                weight_latex = latex(w)
                latex_len = len(weight_latex)
                dynamic_length = BASE_SPRING_LENGTH + max(0, latex_len - MIN_LATEX_LENGTH) * SCALING_FACTOR
                if dynamic_length > max_dynamic_length:
                    max_dynamic_length = dynamic_length
        
        # --- 第二步：使用这个统一的最大长度创建所有边 ---
        for u, v, w in edges_data:
            if w != 0:
                from_id = basis_map[u]
                to_id = basis_map[v]
                
                weight_latex = latex(w)
                weight_str = str(w)
                
                # 创建 edge 字典
                edges.append({
                    "from": from_id,
                    "to": to_id,
                    "weight_latex": weight_latex,
                    "weight_str": weight_str,
                    "length": max_dynamic_length,  # <-- 【新】使用统一的最大长度
                    "title": f"Edge: {str(u)} → {str(v)}\nWeight: {weight_str}",
                    "smooth": {
                        "enabled": True,
                        "type": "curvedCW",
                        "roundness": 0.25
                    },
                    "color": {"color": "#7f00ff"},
                    "width": 2
                })

        nodes_json = json.dumps(nodes, indent=4)
        edges_json = json.dumps(edges, indent=4)
        operator_name_str = str(self.name)

        # 2. Create the HTML template
        html_template = f"""
<!DOCTYPE html>
<html lang="en">
<head>
    <meta charset="UTF-8">
    <title>GraphSurgery Visualization: {operator_name_str}</title>
    <script type="text/javascript" src="https://unpkg.com/vis-network/standalone/umd/vis-network.min.js"></script>
    <script type="text/javascript" src="https://polyfill.io/v3/polyfill.min.js?features=es6"></script>
    <script id="MathJax-script" async src="https://cdn.jsdelivr.net/npm/mathjax@3/es5/tex-mml-chtml.js"></script>
    <style type="text/css">
        html, body {{
            font-family: sans-serif;
            width: 100%;
            height: 100%;
            margin: 0;
            padding: 0;
            overflow: hidden;
        }}
        #graph-container {{
            width: 100%;
            height: 95%;
            border: 1px solid lightgray;
            position: relative;
        }}
        #title {{
            font-size: 24px;
            padding: 10px;
        }}
        .node-label {{
            position: absolute;
            pointer-events: none;
            text-align: center;
            font-size: 14px;
            z-index: 10;
            transform-origin: center;
        }}
        .edge-label {{
            position: absolute;
            pointer-events: none;
            text-align: center;
            color: #6B46C1;  /* 紫色 */
            font-size: 10px;
            font-weight: 600;
            z-index: 5;
            transform-origin: center;
        }}
    </style>
</head>
<body>

<div id="title">Operator: \\({latex(self.name)}\\)</div>
<div id="graph-container"></div>

<script type="text/javascript">
    // Configure MathJax
    window.MathJax = {{
        tex: {{
            inlineMath: [['\\\\(', '\\\\)']],
            displayMath: [['\\\\[', '\\\\]']]
        }},
        startup: {{
            ready: () => {{
                MathJax.startup.defaultReady();
                MathJax.startup.promise.then(() => {{
                    initializeNetwork();
                }});
            }}
        }}
    }};

    // =================================================================
    // === 辅助函数 (REFACTORED HELPER FUNCTIONS) ===
    // =================================================================

    /**
     * 计算弯曲边标签的精确画布位置
     */
    function getEdgeLabelPosition(edgeData, fromPos, toPos) {{
        let midX = (fromPos.x + toPos.x) / 2;
        let midY = (fromPos.y + toPos.y) / 2;

        if (edgeData && edgeData.smooth && edgeData.smooth.enabled) {{
            const dx = toPos.x - fromPos.x;
            const dy = toPos.y - fromPos.y;
            const perpX = -dy;
            const perpY = dx;
            const dist = Math.sqrt(perpX * perpX + perpY * perpY);

            if (dist > 0) {{
                const roundness = edgeData.smooth.roundness || 0.25;
                const direction = -1; // 修正后的方向 (CW)
                const offset = direction * roundness * (dist * 0.4);
                midX += (perpX / dist) * offset;
                midY += (perpY / dist) * offset;
            }}
        }}
        return {{ x: midX, y: midY }};
    }}

    // =================================================================
    // === 主网络初始化 ===
    // =================================================================

    // 全局变量，以便所有事件处理器都能访问
    let network = null;
    let container = null;
    let nodes_data = [];
    let edges_data = [];
    const nodeLabelOverlays = new Map();
    const edgeLabelOverlays = new Map();

    /**
     * 【新】实时更新标签位置的函数
     * 此函数从 "dragging" 和 "zoom" 中提取，用于所有实时更新。
     * 它只更新 DOM 位置和缩放，不重新渲染 MathJax，性能极高。
     */
    function updateLabelPositions() {{
        if (!network) return;
        const scale = network.getScale();

        // 实时更新节点标签位置和缩放
        nodeLabelOverlays.forEach((overlay, nodeId) => {{
            const nodePosition = network.getPositions([nodeId])[nodeId];
            if (nodePosition) {{
                const domPos = network.canvasToDOM({{x: nodePosition.x, y: nodePosition.y}});
                overlay.style.left = domPos.x + 'px';
                overlay.style.top = domPos.y + 'px';
                overlay.style.transform = `translate(-50%, -50%) scale(${{scale}})`;
            }}
        }});

        // 实时更新边标签位置和缩放
        edgeLabelOverlays.forEach((overlay, index) => {{
            const edgeData = edges_data[index];
            if (!edgeData) return;
            
            const edgePositions = network.getPositions([edgeData.from, edgeData.to]);
            if (edgePositions[edgeData.from] && edgePositions[edgeData.to]) {{
                const fromPos = edgePositions[edgeData.from];
                const toPos = edgePositions[edgeData.to];

                // 调用辅助函数
                const {{ x: midX, y: midY }} = getEdgeLabelPosition(edgeData, fromPos, toPos);
                
                const domPos = network.canvasToDOM({{x: midX, y: midY}});
                overlay.style.left = domPos.x + 'px';
                overlay.style.top = domPos.y + 'px';
                overlay.style.transform = `translate(-50%, -50%) scale(${{scale}})`;
            }}
        }});
    }}

    /**
     * 主更新函数：重新绘制所有 LaTeX 标签
     * 这个函数开销较大，因为它会触发 MathJax 重排版。
     * 只在网络稳定后或拖动结束后调用。
     */
    function updateLabels() {{
        if (!network || !container) return;
        const scale = network.getScale();

        // Clear existing overlays
        nodeLabelOverlays.forEach(overlay => overlay.remove());
        nodeLabelOverlays.clear();
        edgeLabelOverlays.forEach(overlay => overlay.remove());
        edgeLabelOverlays.clear();

        // Create new overlays for each node
        nodes_data.forEach(nodeData => {{
            const nodePosition = network.getPositions([nodeData.id])[nodeData.id];
            if (nodePosition) {{
                const domPos = network.canvasToDOM({{x: nodePosition.x, y: nodePosition.y}});
                const overlay = document.createElement('div');
                overlay.className = 'node-label';
                overlay.style.left = domPos.x + 'px';
                overlay.style.top = domPos.y + 'px';
                overlay.style.transform = `translate(-50%, -50%) scale(${{scale}})`;

                let html = `<div>\\\\(${{nodeData.basis_latex}}\\\\)</div>`;
                if (nodeData.energy_latex && nodeData.energy_latex !== '0') {{
                    html += `<div style="color: green; font-size: 12px; margin-top: 2px;">\\\\(${{nodeData.energy_latex}}\\\\)</div>`;
                }}
                overlay.innerHTML = html;
                container.appendChild(overlay);
                nodeLabelOverlays.set(nodeData.id, overlay);
            }}
        }});

        // Create overlays for edges
        edges_data.forEach((edgeData, index) => {{
            if (edgeData.weight_latex) {{
                const edgePositions = network.getPositions([edgeData.from, edgeData.to]);

                if (edgePositions[edgeData.from] && edgePositions[edgeData.to]) {{
                    const fromPos = edgePositions[edgeData.from];
                    const toPos = edgePositions[edgeData.to];

                    const {{ x: midX, y: midY }} = getEdgeLabelPosition(edgeData, fromPos, toPos);
                    
                    const domPos = network.canvasToDOM({{x: midX, y: midY}});
                    const overlay = document.createElement('div');
                    overlay.className = 'edge-label';
                    overlay.style.left = domPos.x + 'px';
                    overlay.style.top = domPos.y + 'px';
                    overlay.style.transform = `translate(-50%, -50%) scale(${{scale}})`;
                    overlay.style.background = 'rgba(255, 255, 255, 0.95)';
                    overlay.style.padding = '3px 6px';
                    overlay.style.borderRadius = '4px';
                    overlay.style.border = '1px solid rgba(107, 70, 193, 0.3)';
                    overlay.style.boxShadow = '0 2px 4px rgba(0, 0, 0, 0.1)';
                    overlay.innerHTML = `\\\\(${{edgeData.weight_latex}}\\\\)`;

                    container.appendChild(overlay);
                    edgeLabelOverlays.set(index, overlay);
                }}
            }}
        }});

        // Re-render MathJax
        MathJax.typesetPromise(Array.from(container.querySelectorAll('.node-label, .edge-label')))
            .catch(err => console.error('MathJax render error:', err));
    }}

    function initializeNetwork() {{
        // 1. Create data sets
        nodes_data = {nodes_json};
        edges_data = {edges_json};

        // DEBUG (保持不变)
        console.log("=== EDGE DEBUG INFO ===");
        edges_data.forEach((edge, index) => {{
            console.log(`Edge ${{index}}: from node ${{edge.from}} to node ${{edge.to}}, weight: ${{edge.weight_str}}`);
        }});
        console.log("=== NODE MAPPING ===");
        nodes_data.forEach(node => {{
            console.log(`Node ${{node.id}}: ${{node.basis_str}}`);
        }});

        const processedNodes = nodes_data.map(node => ({{
            ...node,
            label: '',
            title: `Basis: ${{node.basis_str}}\\nEnergy: ${{node.energy_str}}`
        }}));

        const processedEdges = edges_data.map(edge => ({{
            ...edge,
            label: '',
            title: `Weight: ${{edge.weight_str}}`
        }}));

        const nodes = new vis.DataSet(processedNodes);
        const edges = new vis.DataSet(processedEdges);

        // 2. Get the container
        container = document.getElementById('graph-container');

        // 3. Provide the data
        const data = {{
            nodes: nodes,
            edges: edges
        }};

        // 4. Define options (保持不变)
        const options = {{
            nodes: {{
                font: {{ size: 14, face: 'arial' }},
                borderWidth: 2
            }},
            edges: {{
                smooth: {{
                    enabled: true,
                    type: 'curvedCW', 
                    roundness: 0.25
                }},
                font: {{
                    size: 12,
                    strokeWidth: 3,
                    strokeColor: 'white',
                    color: 'purple',
                    align: 'middle'
                }},
                arrows: {{
                    to: {{ enabled: true, scaleFactor: 0.7 }}
                }},
                width: 2
            }},
            physics: {{
                solver: 'barnesHut',
                
                barnesHut: {{
                    // 全局排斥力：
                    //    这是一个负值，会把所有节点相互推开。
                    //    这就是将您的两个不连通子图彼此分开的力量。
                    gravitationalConstant: -20000, 
                    centralGravity: 0.0, 
                    // 弹簧（边）的设置
                    springLength: 150,
                    springConstant: 0.05,
                    // 防重叠微调：
                    //    这是一个在 0 到 1 之间的因子。
                    //    它会在主要的物理模拟之外，额外施加一个力
                    //    来防止节点（尤其是孤立节点）最终重叠。
                    avoidOverlap: 0.1
                }},
                
                // 保持阻尼（摩擦力），让图最终稳定下来
                damping: 0.09
            }},
            interaction: {{
                hover: true,
                dragNodes: true,
                dragView: true,
                zoomView: true
            }}
        }};

        // 5. Initialize the network
        network = new vis.Network(container, data, options);

        // =================================================================
        // 7. 【已重构】更新事件监听器
        // =================================================================

        // 物理稳定后：
        // 执行一次高开销的 MathJax 重排版，确保最终显示完美。
        network.on("stabilized", updateLabels);

        // 拖动结束后：
        // 同上，执行一次高开销的重排版。
        network.on("dragEnd", updateLabels);

        // 【新】绘制*之后* (每一帧)：
        // 在物理收缩、拖动和缩放的*每一帧*，都调用轻量级的
        // 位置更新函数。这就是解决问题的关键。
        network.on("afterDrawing", updateLabelPositions);
        
        // 我们不再需要 "dragging" 和 "zoom" 的独立监听器，
        // 因为 "afterDrawing" 已经涵盖了它们（以及物理动画）
        // 造成的所有视觉更新。
        // （为保险起见，保留 dragging 和 zoom，并让它们也调用
        // 轻量级函数，以防 afterDrawing 在某些浏览器上表现不佳）

        // 拖动时 (轻量级)：
        network.on("dragging", updateLabelPositions);

        // 缩放时 (轻量级)：
        network.on("zoom", updateLabelPositions);


        // 初始渲染
        network.once("stabilizationIterationsDone", () => {{
            setTimeout(updateLabels, 100);
        }});

        // 渲染标题
        MathJax.typesetPromise([document.getElementById('title')]);
    }}

</script>

</body>
</html>
"""
        # 3. Write to file
        try:
            with open(filename, 'w', encoding='utf-8') as f:
                f.write(html_template)
            
            abs_path = os.path.abspath(filename)
            print(f"Successfully exported graph to '{{abs_path}}'")

            # 4. Open in browser
            if show_in_browser:
                webbrowser.open('file://' + os.path.realpath(filename))
        except Exception as e:
            print(f"Error writing or opening file: {e}")
