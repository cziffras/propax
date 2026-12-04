import dataclasses
from typing import Sequence

import jax
import jax.numpy as jnp

from propax.fluids.generic.eos.pure_terms import DynamicIdeal, DynamicResidual

from .interp import DynamicPieces


def _padded(values, size: int, fill: float):
    tail = jnp.full(values.shape[:-1] + (size - values.shape[-1],), fill, values.dtype)
    return jnp.concatenate([values, tail], axis=-1)


def _common_ideal(terms: Sequence[DynamicIdeal]) -> list:
    size = max(term.n.shape[-1] for term in terms)
    return [
        dataclasses.replace(
            term, n=_padded(term.n, size, 0.0), theta=_padded(term.theta, size, 1.0)
        )
        for term in terms
    ]


def _common_residual(terms: Sequence[DynamicResidual]) -> list:
    """Some terms might have a different number of coefficients, they are padded."""
    size = max(term.n.shape[-1] for term in terms)
    return [
        jax.tree.map(lambda column: _padded(column, size, 0.0), term) for term in terms
    ]


def _common_pieces(channels: Sequence[DynamicPieces]) -> list[DynamicPieces]:
    if len({channel.log_components for channel in channels}) != 1:
        raise ValueError(
            "these fluids store their saturation curves in different forms "
            "and cannot be stacked"
        )
    n_pieces = max(channel.coeffs.shape[0] for channel in channels)
    degree = max(channel.coeffs.shape[1] for channel in channels)

    def aligned(channel: DynamicPieces) -> DynamicPieces:
        extra = n_pieces - channel.coeffs.shape[0]
        return dataclasses.replace(
            channel,
            edges=jnp.pad(channel.edges, (0, extra), mode="edge"),
            coeffs=jnp.pad(
                channel.coeffs,
                ((0, extra), (0, degree - channel.coeffs.shape[1]), (0, 0)),
            ),
        )

    return [aligned(channel) for channel in channels]


def stacked(interfaces: Sequence):
    ideal = _common_ideal([i.eos.ideal_terms[0] for i in interfaces])
    residual = _common_residual([i.eos.residual_terms[0] for i in interfaces])
    rho_sat = _common_pieces([i.saturation.rho_sat for i in interfaces])
    P_sat = _common_pieces([i.saturation.P_sat for i in interfaces])
    name = "+".join(i.fluid_name for i in interfaces)

    aligned = []
    # build a list of interfaces to be stacked
    for k, interface in enumerate(interfaces):
        eos = dataclasses.replace(
            interface.eos,
            ideal_terms=(ideal[k],),
            residual_terms=(residual[k],),
            reference="",
            pseudo_pure=False,
        )
        saturation = dataclasses.replace(
            interface.saturation, eos=eos, rho_sat=rho_sat[k], P_sat=P_sat[k]
        )
        aligned.append(
            dataclasses.replace(
                interface, eos=eos, saturation=saturation, fluid_name=name
            )
        )
    return jax.tree.map(lambda *leaves: jnp.stack(leaves), *aligned)
