from dataclasses import replace
import numpy as np
import pytest
from anyloads.marine_line import LineHydrodynamics,line_morison_force
from anyloads.errors import LoadError


def section():return LineHydrodynamics(.1,1.,.02,2.,.4,3.,.4)


def test_closed_form_crossflow_drag_and_explicit_inertia():
    s=section();f=line_morison_force(s,1000.,2.,.01,[2.,3.,0.],[1.,2.,3.],[0.,0.,0.],[4.,5.,6.],[1.,0.,0.])
    np.testing.assert_allclose(f.components['drag_normal'],[0.,900.,0.])
    np.testing.assert_allclose(f.components['drag_tangential'],[8*np.pi,0.,0.])
    np.testing.assert_allclose(f.components['fluid_inertia'],[4.,60.,90.])
    np.testing.assert_allclose(f.components['added_mass'],[-16.,-100.,-120.])
    np.testing.assert_allclose(sum(f.components.values()),f.force)
    np.testing.assert_allclose(-f.structure_acceleration_derivative,np.diag([4.,20.,20.]))
    assert f.relative_drag_power==pytest.approx(16*np.pi+2700.)


@pytest.mark.parametrize('field,derivative',[(0,'fluid_velocity_derivative'),(1,'fluid_acceleration_derivative'),
                                          (2,'structure_velocity_derivative'),(3,'structure_acceleration_derivative')])
def test_independent_vector_derivatives(field,derivative):
    values=[np.array(x) for x in ((.7,-.3,.8),(.2,.4,-.6),(-.1,.2,.3),(.4,-.2,.5),(.6,.8,0.))]
    f=line_morison_force(section(),1025.,.7,.002,*values);h=6e-6;cols=[]
    for axis in range(3):
        plus=[x.copy() for x in values];minus=[x.copy() for x in values]
        plus[field][axis]+=h;minus[field][axis]-=h
        cols.append((line_morison_force(section(),1025.,.7,.002,*plus).force-line_morison_force(section(),1025.,.7,.002,*minus).force)/(2*h))
    np.testing.assert_allclose(getattr(f,derivative),np.asarray(cols).T,atol=2e-8,rtol=2e-8)


def test_unit_axis_and_length_derivatives_and_rotation_covariance():
    values=[np.array(x) for x in ((.7,-.3,.8),(.2,.4,-.6),(-.1,.2,.3),(.4,-.2,.5),(.6,.8,0.))]
    f=line_morison_force(section(),1025.,.7,.002,*values);h=6e-6;cols=[]
    for axis in range(3):
        plus=values[-1].copy();minus=plus.copy();plus[axis]+=h;minus[axis]-=h
        plus/=np.linalg.norm(plus);minus/=np.linalg.norm(minus)
        cols.append((line_morison_force(section(),1025.,.7,.002,*values[:-1],plus).force-line_morison_force(section(),1025.,.7,.002,*values[:-1],minus).force)/(2*h))
    np.testing.assert_allclose(f.axis_derivative@(np.eye(3)-np.outer(values[-1],values[-1])),np.array(cols).T,atol=2e-8,rtol=2e-8)
    fd=(line_morison_force(section(),1025.,.7+h,.002,*values).force-line_morison_force(section(),1025.,.7-h,.002,*values).force)/(2*h)
    np.testing.assert_allclose(f.length_derivative,fd,atol=2e-8)
    R=np.array([[0.,0.,1.],[1.,0.,0.],[0.,1.,0.]])
    rotated=line_morison_force(section(),1025.,.7,.002,*(R@x for x in values))
    np.testing.assert_allclose(rotated.force,R@f.force,atol=2e-14)
    np.testing.assert_allclose(rotated.structure_acceleration_derivative,R@f.structure_acceleration_derivative@R.T,atol=2e-14)


def test_zero_relative_speed_finite_drag_tangent_and_tangential_inertia_explicit():
    s=replace(section(),inertia_tangential=0.)
    f=line_morison_force(s,1000.,1.,.001,[1.,2.,3.],[1.,0.,0.],[1.,2.,3.],[0.,0.,0.],[1.,0.,0.])
    np.testing.assert_array_equal(f.fluid_velocity_derivative,np.zeros((3,3)))
    np.testing.assert_array_equal(f.force,np.zeros(3));assert f.relative_drag_power==0.


@pytest.mark.parametrize('failure',['section','boolean','axis','length','volume','density','fields','coefficient'])
def test_invalid_force_and_schema_refused(failure):
    s=section();args=[s,1000.,1.,.001,[1.,0.,0.],[0.,0.,0.],[0.,0.,0.],[0.,0.,0.],[1.,0.,0.]]
    if failure=='section':args[0]=s.to_dict()
    elif failure=='boolean':args[4]=[True,0.,0.]
    elif failure=='axis':args[-1]=[2.,0.,0.]
    elif failure=='length':args[2]=0.
    elif failure=='volume':args[3]=-1.
    elif failure=='density':args[1]=float('nan')
    elif failure=='fields':
        d=s.to_dict();d['code']='exec'
        with pytest.raises(LoadError):LineHydrodynamics.from_dict(d)
        return
    else:
        with pytest.raises(LoadError):replace(s,drag_normal=-1.)
        return
    with pytest.raises(LoadError):line_morison_force(*args)


def test_normal_drag_ignores_flow_along_the_line_and_reverses_with_line_motion():
    s=LineHydrodynamics(.1,1.,0.,0.,0.,0.,0.);z=[0.,0.,0.];x=[1.,0.,0.]
    load=lambda u,v:line_morison_force(s,1000.,2.,.01,u,z,v,z,x).force
    np.testing.assert_allclose(load([5.,2.,0.],z),[0.,400.,0.],rtol=1e-15)
    np.testing.assert_allclose(load(z,[5.,2.,0.]),[0.,-400.,0.],rtol=1e-15)
    np.testing.assert_allclose(load([5.,2.,1.],[5.,0.,1.]),[0.,400.,0.],rtol=1e-15)


def test_line_accelerating_with_the_fluid_keeps_only_the_displaced_fluid_force():
    s=LineHydrodynamics(.1,0.,0.,1.,.5,2.,1.5);a=[.3,-.7,1.1];z=[0.,0.,0.]
    f=line_morison_force(s,1000.,2.,.01,z,a,z,a,[.6,0.,.8])
    np.testing.assert_allclose(f.force,1000.*.01*np.array(a),rtol=1e-14)


@pytest.mark.parametrize('speed',[5e-324,1e-170,1e-160,1e-20])
def test_vanishing_relative_speed_gives_a_finite_vanishing_drag(speed):
    z=[0.,0.,0.];f=line_morison_force(section(),1000.,1.,.001,[speed,speed,0.],z,z,z,[1.,0.,0.])
    assert np.abs(f.force).max()<=100.*speed and np.abs(f.fluid_velocity_derivative).max()<=200.*speed


def test_batch_equals_single_evaluations():
    u=np.array([[[.1,.2,.3],[1.,-2.,.5]],[[0.,0.,0.],[-.4,.1,2.]]]);z=[0.,0.,0.];x=[0.,.6,.8]
    f=line_morison_force(section(),1000.,1.,.001,u,z,z,z,x)
    for i in np.ndindex(2,2):
        one=line_morison_force(section(),1000.,1.,.001,u[i],z,z,z,x)
        np.testing.assert_array_equal(f.force[i],one.force)
        np.testing.assert_array_equal(f.axis_derivative[i],one.axis_derivative)
