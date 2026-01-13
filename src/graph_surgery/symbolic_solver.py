# symbolic_solver.py
from typing import List, Optional, Tuple

from sympy import (
    symbols, Matrix, conjugate, zeros, eye, init_printing, 
    pprint, diag, Symbol, latex, Add, Mul, simplify, 
    Rational, re, Dummy, cos, S, sqrt
)

# 导入我们刚刚定义的 QuantumOperator 类
from .operator import QuantumOperator

# --- 超算符函数 ---

def superoperator_D(X_op: QuantumOperator, P0_op: QuantumOperator, Q0_op: QuantumOperator):
    """
    计算算符 X_op 的块对角部分 D(X) = P0*X*P0 + Q0*X*Q0.
    所有输入的算符必须具有相同的基底。
    P0_op 和 Q0_op 是投影算符。
    """
    # 直接用算符类的乘法进行计算
    D_X = P0_op * X_op * P0_op + Q0_op * X_op * Q0_op
    
    # 构建新算符的名称，例如 D(X_name)
    try:
        new_name_str = f"\\mathcal{{D}}({latex(X_op.name)})"
        new_name = Symbol(new_name_str)
    except Exception:
        new_name = Symbol(f"D({X_op.name})") # Latex 转换失败时的后备方案
        
    D_X.name = new_name  # 更新新算符的名称
    
    return D_X

def superoperator_O(X_op: QuantumOperator, P0_op: QuantumOperator, Q0_op: QuantumOperator):
    """
    计算算符 X_op 的块非对角部分 O(X) = P0*X*Q0 + Q0*X*P0.
    所有输入的算符必须具有相同的基底。
    P0_op 和 Q0_op 是投影算符。
    """
    # 直接用算符类的乘法进行计算
    O_X = P0_op * X_op * Q0_op + Q0_op * X_op * P0_op
    
    # 构建新算符的名称，例如 O(X_name)
    try:
        new_name_str = f"\\mathcal{{O}}({latex(X_op.name)})"
        new_name = Symbol(new_name_str)
    except Exception:
        new_name = Symbol(f"O({X_op.name})") # Latex 转换失败时的后备方案

    O_X.name = new_name  # 更新新算符的名称
    
    return O_X

def superoperator_L(X_op: QuantumOperator, 
                    H0_diag_op: QuantumOperator, 
                    P0_op: QuantumOperator, 
                    Q0_op: QuantumOperator):
    """
    计算超算符 L(X) = sum_{i,j} <i|O(X)|j> / (E_i - E_j) * |i><j|.
    X_op 是要操作的算符。
    H0_diag_op 是未扰动的哈密顿量，在当前基底下必须是对角的。
    P0_op 和 Q0_op 是定义低能和高能子空间的投影算符。
    所有输入的算符必须具有相同的基底。
    """
    if not (isinstance(X_op, QuantumOperator) and 
            isinstance(H0_diag_op, QuantumOperator) and 
            isinstance(P0_op, QuantumOperator) and 
            isinstance(Q0_op, QuantumOperator)):
        raise TypeError("All inputs X_op, H0_diag_op, P0_op, Q0_op must be QuantumOperator instances.")

    if not (X_op.basis == H0_diag_op.basis == P0_op.basis == Q0_op.basis):
        bases_info = (f"X_op basis: {[str(s) for s in X_op.basis]}\n"
                      f"H0_diag_op basis: {[str(s) for s in H0_diag_op.basis]}\n"
                      f"P0_op basis: {[str(s) for s in P0_op.basis]}\n"
                      f"Q0_op basis: {[str(s) for s in Q0_op.basis]}")
        raise ValueError(f"All operators for superoperator_L must share the same basis.\n{bases_info}")

    if not H0_diag_op.matrix.is_diagonal():
        raise ValueError("H0_diag_op.matrix must be diagonal for this implementation of L_superoperator.")

    # 1. 计算 X 的块非对角部分 O(X)
    # 为了不创建临时的 QuantumOperator 对象，直接计算矩阵
    X_od_matrix = P0_op.matrix * X_op.matrix * Q0_op.matrix + \
                  Q0_op.matrix * X_op.matrix * P0_op.matrix
    
    LX_matrix = zeros(X_op.dim, X_op.dim)
    H0_diag_elements = [H0_diag_op.matrix[i,i] for i in range(H0_diag_op.dim)]
    
    # 2. 遍历 O(X) 的矩阵元，计算 L(X) 的矩阵元
    for r in range(X_op.dim):
        for c in range(X_op.dim):
            if X_od_matrix[r,c] != 0: # 只处理 O(X) 中的非零元素
                current_numerator = X_od_matrix[r,c]
                energy_denominator = H0_diag_elements[r] - H0_diag_elements[c]

                if energy_denominator == 0:
                    # 标准SW公式在此失效
                    error_msg = (f"Energy denominator is zero for non-zero O(X)[{r},{c}] component! "
                                 f"Basis state r: '{X_op.basis[r]}', Basis state c: '{X_op.basis[c]}'. "
                                 f"E_r = {H0_diag_elements[r]}, E_c = {H0_diag_elements[c]}. "
                                 "This indicates a degeneracy problem for standard SW.")
                    raise ValueError(error_msg)
                
                LX_matrix[r,c] = current_numerator / energy_denominator

    try:
        new_name_str = f"\\mathcal{{L}}({latex(X_op.name)})"
        new_name = Symbol(new_name_str)
    except Exception:
        new_name = Symbol(f"L({X_op.name})")
            
    return QuantumOperator.from_matrix(LX_matrix, list(X_op.basis), new_name)

# --- 辅助函数 ---

def get_projectors_for_basis(current_basis_symbols, low_energy_subset_symbols, P0_name_sym=Symbol('P_0', commutative=False), Q0_name_sym=Symbol('Q_0', commutative=False)):
    dim = len(current_basis_symbols)
    P0_matrix = zeros(dim, dim)
    
    basis_index_map = {symbol: i for i, symbol in enumerate(current_basis_symbols)}
    
    for basis_ket in low_energy_subset_symbols:
        if basis_ket not in basis_index_map:
            raise ValueError(f"Basis symbol '{basis_ket}' from low_energy_subset is not in the current_basis_symbols.")
        i = basis_index_map[basis_ket]
        P0_matrix[i,i] = 1
        
    P0_op = QuantumOperator.from_matrix(P0_matrix, list(current_basis_symbols), P0_name_sym)
    Q0_op = QuantumOperator.from_matrix(eye(dim) - P0_matrix, list(current_basis_symbols), Q0_name_sym)
    return P0_op, Q0_op


def decompose_and_rebase_hamiltonian(
    h_eff: QuantumOperator,
    new_basis_symbols: Optional[List[Symbol]] = None,
    h0_prime_name_str: str = 'H_0_prime',
    v_prime_name_str: str = 'V_prime'
) -> Tuple[QuantumOperator, QuantumOperator]:
    current_matrix = h_eff.matrix
    current_basis = h_eff.basis
    dim_current = h_eff.dim

    diag_elements_h_eff = [current_matrix[i, i] for i in range(dim_current)]
    h0_prime_matrix_current_basis = diag(*diag_elements_h_eff)
    v_prime_matrix_current_basis = current_matrix - h0_prime_matrix_current_basis

    if new_basis_symbols is not None:
        if not all(s in current_basis for s in new_basis_symbols):
            missing = [s for s in new_basis_symbols if s not in current_basis]
            raise ValueError(f"New basis symbols {missing} are not in H_eff's original basis.")
        if len(new_basis_symbols) != len(set(new_basis_symbols)):
            raise ValueError("new_basis_symbols contains duplicate elements.")

        dim_new = len(new_basis_symbols)
        perm_indices_from_old = [current_basis.index(s) for s in new_basis_symbols]
        new_diag_elements_h0_prime = [diag_elements_h_eff[old_idx] for old_idx in perm_indices_from_old]
        final_h0_prime_matrix = diag(*new_diag_elements_h0_prime)
        final_v_prime_matrix = Matrix(dim_new, dim_new,
            lambda r_new, c_new: v_prime_matrix_current_basis[perm_indices_from_old[r_new], perm_indices_from_old[c_new]]
        )
        final_basis = list(new_basis_symbols)
    else:
        final_h0_prime_matrix = h0_prime_matrix_current_basis
        final_v_prime_matrix = v_prime_matrix_current_basis
        final_basis = list(current_basis)

    h0_prime = QuantumOperator.from_matrix(final_h0_prime_matrix, final_basis, Symbol(h0_prime_name_str, commutative=False))
    v_prime = QuantumOperator.from_matrix(final_v_prime_matrix, final_basis, Symbol(v_prime_name_str, commutative=False))
    
    return h0_prime, v_prime


# --- 主 SW 变换函数 ---

def compute_effective_hamiltonian(H0: QuantumOperator, V: QuantumOperator, P0: QuantumOperator, Q0: QuantumOperator, print_steps=False):
    Vd = superoperator_D(V, P0, Q0)
    Vod = superoperator_O(V, P0, Q0)

    half = QuantumOperator.from_matrix(Rational(1,2)*eye(len(H0.basis)), H0.basis, name=Rational(1,2))

    S1 = superoperator_L(Vod, H0, P0, Q0)
    S1.name = Symbol('S_1')  

    Hp_eff_0 = P0 * H0 * P0
    Hp_eff_0.name = Symbol('Hp_eff^0')  
    Hq_eff_0 = Q0 * H0 * Q0
    Hq_eff_0.name = Symbol('Hq_eff^0')  

    Hp_eff_1 = P0 * V * P0
    Hp_eff_1.name = Symbol('Hp_eff^1') 
    Hq_eff_1 = Q0 * V * Q0
    Hq_eff_1.name = Symbol('Hq_eff^1')  

    H_eff_2_block_diag = half * (S1 * Vod - Vod * S1)
    Hp_eff_2 = P0 * H_eff_2_block_diag * P0
    Hp_eff_2.name = Symbol('Hp_eff^2')
    Hq_eff_2 = Q0 * H_eff_2_block_diag * Q0
    Hq_eff_2.name = Symbol('Hq_eff^2')

    Vd_S1 = Vd * S1 - S1 * Vd
    L_Vd_S1 = superoperator_L(Vd_S1, H0, P0, Q0)
    
    H_eff_3_block_diag = half * (Vod * L_Vd_S1 - L_Vd_S1 * Vod)
    
    Hp_eff_3 = P0 * H_eff_3_block_diag * P0
    Hp_eff_3.name = Symbol('Hp_eff^3') 
    Hq_eff_3 = Q0 * H_eff_3_block_diag * Q0
    Hq_eff_3.name = Symbol('Hq_eff^3')  

    Hp_eff = Hp_eff_0 + Hp_eff_1 + Hp_eff_2 + Hp_eff_3
    Hp_eff.name = Symbol('Hp_eff')  
    Hq_eff = Hq_eff_0 + Hq_eff_1 + Hq_eff_2 + Hq_eff_3
    Hq_eff.name = Symbol('Hq_eff') 
    
    H_eff = Hp_eff + Hq_eff
    H_eff.name = Symbol('H_eff')  

    if print_steps:
        print("--- 1st Order Generator S1 ---")
        S1.display()
        print("\n--- 0th Order Hamiltonian ---")
        Hp_eff_0.display()
        Hq_eff_0.display()
        print("\n--- 1st Order Hamiltonian ---")
        Hp_eff_1.display()
        Hq_eff_1.display()
        print("\n--- 2nd Order Hamiltonian ---")
        Hp_eff_2.display()
        Hq_eff_2.display()
        print("\n--- 3rd Order Hamiltonian ---")
        Hp_eff_3.display()
        Hq_eff_3.display()
        print("\n--- Total Effective Hamiltonian (P-space) ---")
        Hp_eff.display()
        print("\n--- Total Effective Hamiltonian (Q-space) ---")
        Hq_eff.display()
        
    return Hp_eff, Hq_eff, H_eff