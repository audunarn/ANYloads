"""Data-only fully submerged line Morison loads and analytic derivatives.

WORLD xyz, SI. Normal drag uses projected D*length, tangential drag pi*D*length.
Represented length is current geometry; displaced volume is reference material
volume. Explicit Cm coefficients multiply prescribed fluid acceleration; Ca
coefficients multiply structural acceleration. Buoyancy is owned by the line
mechanics and is deliberately absent here. No user-code deserialization.
"""
from dataclasses import dataclass
import math
import numpy as np
from .marine import _real
from .errors import LoadError

API_VERSION='marine_line_loads_v1'


@dataclass(frozen=True)
class LineHydrodynamics:
    diameter: float
    drag_normal: float
    drag_tangential: float
    added_mass_normal: float
    added_mass_tangential: float
    inertia_normal: float
    inertia_tangential: float

    def __post_init__(self):
        for name in self.__dataclass_fields__:
            object.__setattr__(self,name,_real(getattr(self,name),name,
                positive=name=='diameter',nonnegative=name!='diameter'))

    def to_dict(self):return {name:getattr(self,name) for name in self.__dataclass_fields__}

    @classmethod
    def from_dict(cls,data):
        if type(data) is not dict or set(data)!=set(cls.__dataclass_fields__):
            raise LoadError('exact named line hydrodynamics fields required')
        return cls(**data)


@dataclass(frozen=True)
class LineMorisonForce:
    force: np.ndarray
    fluid_velocity_derivative: np.ndarray
    fluid_acceleration_derivative: np.ndarray
    structure_velocity_derivative: np.ndarray
    structure_acceleration_derivative: np.ndarray
    axis_derivative: np.ndarray
    length_derivative: np.ndarray
    components: dict
    relative_drag_power: np.ndarray


def line_morison_force(section,density,represented_length,displaced_volume,
                       fluid_velocity,fluid_acceleration,structure_velocity,
                       structure_acceleration,axis):
    """One segment-end lump, with analytic partials at fixed other arguments.

    Axis derivative is the extension of P=I-tt.T, Q=tt.T to ambient axis space;
    mechanical callers compose it with the derivative of the unit segment axis.
    Fluid velocity already includes waves/current; no separate current force.
    """
    if type(section) is not LineHydrodynamics:raise LoadError('named LineHydrodynamics required')
    rho=_real(density,'density',positive=True)
    length=_real(represented_length,'represented length',positive=True)
    volume=_real(displaced_volume,'displaced volume',nonnegative=True)
    try:
        arrays=[]
        for value in (fluid_velocity,fluid_acceleration,structure_velocity,structure_acceleration,axis):
            if any(isinstance(x,(bool,np.bool_)) for x in np.asarray(value,dtype=object).flat):raise ValueError('boolean kinematics refused')
            raw=np.asarray(value)
            if raw.ndim<1 or raw.shape[-1]!=3 or raw.dtype.kind not in 'iuf' or not np.isfinite(raw).all():
                raise ValueError('finite real xyz required')
            arrays.append(np.asarray(raw,dtype=float))
        u,af,v,a,t=np.broadcast_arrays(*arrays)
    except (TypeError,ValueError,OverflowError) as error:
        raise LoadError('invalid line kinematic batches') from error
    if not np.allclose(np.linalg.norm(t,axis=-1),1.,rtol=0.,atol=1e-12):raise LoadError('unit line axis required')
    eye=np.broadcast_to(np.eye(3),t.shape[:-1]+(3,3))
    outer=lambda x,y:x[..., :,None]*y[...,None,:]
    apply=lambda A,x:np.einsum('...ij,...j->...i',A,x)
    Q=outer(t,t);P=eye-Q;rel=u-v;wn=apply(P,rel);wt=apply(Q,rel)
    def drag(w,coefficient):
        speed=np.linalg.norm(w,axis=-1)
        inv=np.divide(1.,speed,out=np.zeros_like(speed),where=speed>0.)
        return coefficient*speed[...,None]*w,coefficient*(speed[...,None,None]*eye+inv[...,None,None]*outer(w,w))
    dn,Gn=drag(wn,.5*rho*section.diameter*length*section.drag_normal)
    dt,Gt=drag(wt,.5*rho*math.pi*section.diameter*length*section.drag_tangential)
    Ca=rho*volume*(section.added_mass_normal*P+section.added_mass_tangential*Q)
    Cm=rho*volume*(section.inertia_normal*P+section.inertia_tangential*Q)
    fluid=apply(Cm,af);added=-apply(Ca,a)
    G=Gn@P+Gt@Q
    axis_map=lambda x:np.sum(t*x,axis=-1)[...,None,None]*eye+outer(t,x)
    axis_gradient=(-Gn+Gt)@axis_map(rel)+rho*volume*(
        (section.inertia_tangential-section.inertia_normal)*axis_map(af)
        -(section.added_mass_tangential-section.added_mass_normal)*axis_map(a))
    components=dict(drag_normal=dn,drag_tangential=dt,fluid_inertia=fluid,added_mass=added)
    force=dn+dt+fluid+added
    length_gradient=(dn+dt)/length
    power=np.sum((dn+dt)*rel,axis=-1)
    if not all(np.isfinite(x).all() for x in (force,G,Cm,Ca,axis_gradient,length_gradient,power)):
        raise LoadError('nonfinite line hydrodynamic force/tangent')
    return LineMorisonForce(force,G,Cm,-G,-Ca,axis_gradient,length_gradient,components,power)
