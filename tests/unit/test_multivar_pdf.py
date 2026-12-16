# SPDX-FileCopyrightText: 2026 c3s-cordex-ml
# SPDX-License-Identifier: MIT

from __future__ import annotations

import pytest

from ml_evaluation.viz.plot_multivar_pdf import _plot_variable_pdf_panel


@pytest.mark.parametrize("tags", [["TARG", "pred"], ["targ", "PRED"]])
def test_panel_rejects_unknown_target_pred_tag(tags: list[str]) -> None:
    """A mistyped TARG/PRED tag raises before anything is read or drawn."""
    with pytest.raises(ValueError, match="'TARG' or 'PRED'"):
        _plot_variable_pdf_panel(
            None,
            "pr",
            ["/nonexistent/a", "/nonexistent/b"],
            tags,
            [0, 0],
            ["t", "p"],
            ["k", "r"],
            None,
            None,
            True,
        )
