# Copyright 2026 Felix Salazar
#
# Licensed under the Apache License, Version 2.0 (the "License");
# you may not use this file except in compliance with the License.
# You may obtain a copy of the License at
#
#     http://www.apache.org/licenses/LICENSE-2.0
#
# Unless required by applicable law or agreed to in writing, software
# distributed under the License is distributed on an "AS IS" BASIS,
# WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
# See the License for the specific language governing permissions and
# limitations under the License.

"""Tests for MaterialDB domain+weak_form binding and monolithic DOFManager."""

from __future__ import annotations

import numpy as np

from awkt.dof import DOFManager, DirichletBC, Field
from awkt.materials import MaterialDB
from awkt.weak_forms import DiffusionForm, LinearElasticityForm
from tests.conftest import make_unit_square_mesh


def test_material_db_binds_to_domain_and_weak_form() -> None:
    """Verify MaterialDB assigns distinct materials per (domain, weak_form) and evaluates dk/dT."""
    geom = make_unit_square_mesh(2, 2, cell_type="quad4", split_x=True)

    wf_diff = DiffusionForm("T", domains=("left_dom", "right_dom"), name="heat")
    wf_elast = LinearElasticityForm("u", domains=("left_dom",), name="mech")

    mdb = MaterialDB()
    mdb.define_material("copper_thermal", k=lambda T: 380.0 + 0.1 * T)
    mdb.define_material("copper_mech", E=110e9, nu=0.34)
    mdb.define_material("ceramic", k=5.0)

    # Same domain ('left_dom') gets different materials for different weak forms
    mdb.assign("left_dom", wf_diff, "copper_thermal")
    mdb.assign("left_dom", wf_elast, "copper_mech")
    mdb.assign("right_dom", wf_diff, "ceramic")

    m_heat_left = mdb.resolve(1, wf_diff, geometry=geom)
    m_mech_left = mdb.resolve(1, wf_elast, geometry=geom)
    m_heat_right = mdb.resolve(2, wf_diff, geometry=geom)

    assert m_heat_left.name == "copper_thermal"
    assert m_mech_left.name == "copper_mech"
    assert m_heat_right.name == "ceramic"

    T_qp = np.full((3, 4), 100.0)
    k_vals = m_heat_left.evaluate("k", 3, 4, fields={"T": T_qp})
    dk_dT = m_heat_left.evaluate_derivative("k", "T", 3, 4, fields={"T": T_qp})
    np.testing.assert_allclose(k_vals, 390.0)
    np.testing.assert_allclose(dk_dT, 0.1)


def test_dof_manager_multi_domain_and_dirichlet() -> None:
    """Verify domain-restricted fields and component-wise Dirichlet BC collection."""
    geom = make_unit_square_mesh(4, 2, cell_type="quad4", split_x=True)
    # 'u' lives only on left_dom (x <= 0.5), 'T' lives on both domains
    dof_mgr = DOFManager(
        geom,
        [
            Field("u", n_components=2, domains=("left_dom",)),
            Field("T", n_components=1),
        ],
    )
    left_nodes = geom.get_nodes_by_tags(["left_dom"], ref_dim=2)
    assert dof_mgr.n_dofs == 2 * left_nodes.size + geom.n_nodes

    bcs = [
        DirichletBC("u", boundaries=("left",), value=0.0, components=(0,)),
        DirichletBC("T", boundaries=("right",), value=lambda coords, t: 100.0 + coords[:, 1]),
    ]
    d_dofs, d_vals, free_dofs = dof_mgr.collect_dirichlet(bcs, time=0.0)
    assert d_dofs.size == 3 + 3  # 3 nodes on left (ux only) + 3 nodes on right (T)
    assert free_dofs.size + d_dofs.size == dof_mgr.n_dofs
    assert np.all(d_vals[:3] == 0.0)
    np.testing.assert_allclose(d_vals[3:], np.array([100.0, 100.5, 101.0]))
