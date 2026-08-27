import numpy as np
import jax
import jax.numpy as jnp
import functools # For jax.jit static methods
from typing import NamedTuple, Tuple, Any, Callable
import math

from pytranskit.backend.transforms import *




#~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~
#                                  Transformer
#~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~

# This is essentially a factory pattern that wraps the transformer around whatever engine you want.
class Transformer:
    def __init__(self, engine:ITransportEngine, xref=None, yref=None):
        self.Engine = engine
        self.ref_bind(xref, yref)
    
    def ref_bind(self, xref, yref):
        self.xref = xref
        self.yref = yref

    def Forward(self, xsig, ysig):
        return self.Engine.Forward(self.xref, self.yref, xsig,ysig)
    
    def Inverse(self, state: TransportState, xnew=None):
        xref = xnew if xnew is not None else self.xref
        return self.Engine.Inverse(state, xref, self.yref)

    @staticmethod
    def Get_CDT(xref=None, yref=None): return Transformer(CDT_Engine, xref, yref)
    @staticmethod
    def Get_SCDT(xref=None, yref=None): return Transformer(SCDT_Engine, xref, yref)
    @staticmethod
    def Get_RCDT(xref=None, yref=None): return Transformer(RadonCDT_Engine, xref, yref)

