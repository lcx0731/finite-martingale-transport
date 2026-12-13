"""Educational finite martingale transport; not investment advice."""

from .model import Distribution, convex_order
from .certificate import Certificate, CertificateError, verify
from .solver import InfeasibleMarginals, bound

__all__ = ["Distribution", "convex_order", "Certificate", "CertificateError", "verify",
           "InfeasibleMarginals", "bound"]
