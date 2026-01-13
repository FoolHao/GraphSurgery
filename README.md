# GraphSurgery

**GraphSurgery** is a Python library for calculating effective Hamiltonians in quantum systems using the Schrieffer-Wolff (SW) transformation. It uniquely combines symbolic algebra with graph theory to offer a flexible and powerful tool for both analytical and numerical approaches.

## Core Features

*   **Dual Representation Engine**: Operators can be seamlessly represented as:
    *   **Symbolic Matrices**: Leveraging `sympy` for exact, analytical calculations.
    *   **Graphs**: Using a sparse graph representation, ideal for efficient, large-scale numerical algorithms.
*   **Complementary Solvers**:
    *   **Symbolic Solver**: Performs a rigorous algebraic expansion of the SW transformation, yielding analytical expressions.
    *   **Graph-based Solver**: Implements the SW transformation as a "graph surgery" algorithm, which finds and evaluates paths on the operator graph.
*   **Interactive Visualization**:
    *   Generate beautiful, interactive, and self-contained HTML visualizations of any operator with a single command: `operator.draw()`.
    *   Powered by **Vis.js** and **MathJax** for high-quality layout and perfect LaTeX rendering of states and couplings.

## Installation

This project is managed with Pip.

**Install the Package**: Clone the repository and install the package in "editable" mode. This makes the library importable and ensures your changes are reflected immediately.

```bash
# Install in editable mode
pip install -e .
```

## Quick Start

Here's a simple example of how to define an operator and visualize it.

```python
from graph_surgery.operator import QuantumOperator
from sympy import symbols

# 1. Define basis states and symbolic parameters
ket_0, ket_1 = symbols('|0> |1>', commutative=False)
delta, g = symbols('Delta g')

# 2. Create an operator from its connections
H = QuantumOperator.from_connections(
    basis_symbols=[ket_0, ket_1],
    name=symbols('H'),
    self_energies={ket_1: delta},
    edges=[
        (ket_0, ket_1, g),
        (ket_1, ket_0, g)
    ]
)

# 3. Display the operator's matrix form
print("Operator Matrix:")
H.display()

# 4. Generate an interactive visualization
# This will create an HTML file and open it in your browser.
print("\nGenerating interactive graph...")
H.draw()
```

This script will print the operator's matrix and then open a new tab in browser with an interactive visualization of the Hamiltonian.