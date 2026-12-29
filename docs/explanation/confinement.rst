Confinement physics: quasisymmetry, omnigenity, stability
=========================================================

The pages :doc:`variational-problem` and :doc:`iteration` derive the *solver* physics, including
the energy functional whose stationary point is an equilibrium, and the
numerics that find it. This page derives the **target functionals** that a
stellarator-design campaign puts in front of that equilibrium: the confinement
and stability metrics of :mod:`vmex.core.omnigenity`,
:mod:`vmex.core.optimize`, :mod:`vmex.core.nyquist`,
:mod:`vmex.core.stability` and :mod:`vmex.core.bootstrap`. It is the
first-principles companion to :doc:`/reference/objectives`, which catalogs the same
quantities as ready-to-use optimizer terms.

The unifying object is the field strength :math:`|B|` expressed in **Boozer
coordinates**: quasisymmetry, omnigenity, and the neoclassical transport that
they control are all statements about the angular structure of :math:`|B|` at
fixed flux label, and are cleanest in the coordinates in which field lines are
straight *and* the parallel current is a flux function.

.. contents:: On this page
   :local:
   :depth: 1


Boozer coordinates
------------------

Motivation
~~~~~~~~~~

Guiding-center orbits — and therefore neoclassical transport, fast-ion
confinement, and the bootstrap current — depend on the magnetic geometry almost
entirely through the variation of :math:`|B|` along and across field lines.
Boozer coordinates :math:`(s, \theta_B, \zeta_B)` are the flux coordinates that
make this variation maximally transparent: field lines are straight,

.. math::

   \frac{d\theta_B}{d\zeta_B} = \iota(s),

and the covariant representation of :math:`\mathbf B` collapses to the two
surface functions

.. math::

   \mathbf B = \nabla\psi\times\nabla\theta_B + \iota\,\nabla\zeta_B\times\nabla\psi
             = I(s)\,\nabla\theta_B + G(s)\,\nabla\zeta_B + \beta_*\,\nabla\psi,

where :math:`2\pi I(s)` is the toroidal current inside :math:`s`, :math:`2\pi
G(s)` the poloidal current outside it (VMEC's ``buco`` and ``bvco``,
:func:`~vmex.core.fields.surface_currents`), and :math:`\psi=\Phi/2\pi` is
the toroidal flux per radian. Because :math:`I` and :math:`G` are flux
functions, the magnetic differential equation for the coordinate shift is
linear and can be solved surface by surface.

Construction
~~~~~~~~~~~~

Starting from the straight-field-line (VMEC) angles :math:`(\theta,\zeta)` with
the renormalized poloidal angle :math:`u=\theta+\lambda`, the Boozer angles
differ by a single periodic scalar :math:`\nu(s,\theta,\zeta)`:

.. math::

   \theta_B = \theta + \lambda + \iota\,\nu, \qquad
   \zeta_B  = \zeta + \nu .

The shift :math:`\nu` follows from the covariant field. Introduce the periodic
part :math:`w` of the Boozer generating potential, fixed by

.. math::

   \frac{\partial w}{\partial\theta} = B_\theta, \qquad
   \frac{\partial w}{\partial\zeta}  = B_\zeta,

with :math:`B_\theta,B_\zeta` the covariant components on the surface
(:func:`~vmex.core.fields.magnetic_fields`). ``booz_xform_jax``'s kernel
inverts this spectrally: the non-axisymmetric (:math:`m\ne 0`) harmonics of
:math:`w` come from :math:`B_\theta` and the axisymmetric (:math:`m=0`)
harmonics from :math:`B_\zeta`, matching the mode split of the Fortran
``booz_xform``. The coordinate shift is then

.. math::

   \nu = \frac{w - I(s)\,\lambda}{G(s) + \iota(s)\,I(s)} .

Finally the Boozer :math:`|B|` spectrum is obtained by the angle-transform
quadrature, weighting :math:`|B|` (evaluated on the VMEC grid) by the Jacobian
of the angle map:

.. math::

   \hat B^{B}_{mn}(s) = \Bigl\langle\,|B|\,
      \cos\!\bigl(m\,\theta_B - n\,\zeta_B\bigr)\,
      \frac{\partial(\theta_B,\zeta_B)}{\partial(\theta,\zeta)}\Bigr\rangle,

the angle bracket being the surface average over the original
:math:`(\theta,\zeta)` grid. These are the ``bmnc_b`` coefficients (physical
mode numbers ``xm_b``, ``xn_b``) consumed by every metric below.

One transform implementation (``booz_xform_jax``'s) executes these
equations; vmex only feeds it. The host driver
:func:`vmex.core.boozer.run_booz_xform` calls it on a ``wout_*.nc`` file and
writes a standard ``boozmn_*.nc`` (used by ``vmex --booz`` and by
:func:`~vmex.core.qi.quasi_isodynamic_residual_from_wout`). The
traceable :func:`~vmex.core.omnigenity.boozer_spectrum_state` calls the same
jittable kernel in memory on wout-convention tables built from the solver's
internal state (:func:`~vmex.core.boozer_tables.boozer_input_tables`), so
the Boozer spectrum (and any metric built on it) carries exact implicit
gradients. The two routes differ only through the table construction (the
wout file stores half-mesh finite-difference averages of some families) and
agree on the bundled QI deck to a measured :math:`1.7\times10^{-6}\,B_{00}`
absolute and :math:`2\times10^{-5}` relative on the dominant modes.


Quasisymmetry
-------------

Confinement rationale
~~~~~~~~~~~~~~~~~~~~~~

A field is **quasisymmetric** when :math:`|B|` depends on the two Boozer angles
only through a single linear combination,

.. math::

   |B| = |B|\bigl(s,\; M\theta_B - N\zeta_B\bigr),

for a fixed integer helicity :math:`(M,N)`. The magnitude, not the vector
field, need only be symmetric: this is enough for the guiding-center Lagrangian
to acquire an ignorable angle, hence a conserved canonical momentum and confined
collisionless orbits — the same confinement a true axisymmetric tokamak enjoys,
but in a compact 3D device. The helicity fixes the family
(:class:`~vmex.core.optimize.QuasisymmetryRatioResidual`, ``helicity_n`` in
units of ``nfp``):

.. list-table::
   :header-rows: 1
   :widths: 26 20 54

   * - family
     - :math:`(M,N)`
     - :math:`|B|` contours in Boozer angles
   * - QA (quasi-axisymmetric)
     - :math:`(1,0)`
     - close toroidally (tokamak-like)
   * - QH (quasi-helical)
     - :math:`(1,\pm\mathrm{nfp})`
     - close helically
   * - QP (quasi-poloidal)
     - :math:`(0,1)`
     - close poloidally (QI-like)

The two-term residual
~~~~~~~~~~~~~~~~~~~~~~

Rather than Fourier-filter the Boozer spectrum, ``vmex`` uses the
Landreman–Paul *two-term* local residual, which is an exact pointwise
diagnostic of the same condition and needs no mode truncation. On each
requested surface, sampled on a uniform :math:`(\theta,\phi)` grid,

.. math::

   f_{\mathrm{QS}} =
   \frac{(\mathbf B\times\nabla B\cdot\nabla\psi)\,(N-\iota M)
       - (\mathbf B\cdot\nabla B)\,(M G + N I)}{B^{3}},

with :math:`M=` ``helicity_m``, :math:`N=` ``helicity_n``\ :math:`\times`\
``nfp``, and :math:`G,I` the Boozer covariant averages ``bvco``/``buco``; this
is the residual inside eq. (1) of Landreman & Paul, Phys. Rev. Lett. 128,
035001 (2022). The key algebraic fact is that :math:`f_{\mathrm{QS}}`
**vanishes identically iff** :math:`|B|` is quasisymmetric with helicity
:math:`(M,N)` (Helander, Rep. Prog. Phys. 77, 087001 (2014)); there is no
residual symmetry-breaking harmonic left to penalize. The flux-surface sum
:math:`\sum f_{\mathrm{QS}}^2`, weighted by the surface measure
:math:`\sqrt{\mathrm{nfp}\,\Delta\theta\,\Delta\phi\,|\sqrt g|/V'}`, is
simsopt's ``QuasisymmetryRatioResidual`` A/B formula on the same grid with the
same weighting. No simsopt oracle runs in this test suite, so the gated
comparison is VMEX's own traceable lane against its wout lane
(``tests/test_optimize_traceable_qs.py``). Kept in
Gauss–Newton (per-point) form, it feeds the least-squares driver as an exact
residual vector rather than a pre-summed scalar. The metric is evaluated from
the parity-proven wout tables (:mod:`vmex.core.nyquist`) and also exposes a
traceable ``residuals_state`` lane, so the *same* term optimizes under both
``jac=None`` and ``jac="implicit"`` (see :doc:`/reference/objectives`).


The radial label in this objective is the VMEC mesh coordinate :math:`s`.
For a nonuniform toroidal flux profile (``APHI``), the signed derivative
:math:`d\psi/ds` varies with radius. Both evaluations use the half-mesh
``phips`` in :math:`\nabla\psi=(d\psi/ds)\nabla s`. Using the edge flux
instead can produce a spurious residual even in axisymmetry. Reversing
the poloidal coordinate reverses both the Jacobian and ``phips``.


Omnigenity and quasi-isodynamicity
----------------------------------

Omnigenity generalizes quasisymmetry: it asks only that the **bounce-averaged
radial drift of trapped particles vanish**, without requiring a symmetry of
:math:`|B|`. Equivalently (Cary & Shasharina 1997), the second adiabatic
invariant

.. math::

   \mathcal J_\parallel(s,\alpha;B^*) = \oint v_\parallel\,d\ell,
   \qquad v_\parallel \propto \sqrt{1 - B/B^*},

is a flux function, independent of the field-line label :math:`\alpha` at every
trapping level :math:`B^*`. Every quasisymmetric field is omnigenous; the
converse is not true, which leaves omnigenity the larger (and for
poloidally-closed contours, bootstrap-suppressing) design space. A **quasi-
isodynamic** (QI) field is an omnigenous field whose :math:`|B|` contours close
**poloidally** (:math:`M=0`), so that the trapped-particle precession is purely
poloidal and the bootstrap current is small by construction. This is the target of the
nfp1–nfp4 decks in ``examples/data/``.

.. _confinement-mapped-pwo:

pwO contour variance
~~~~~~~~~~~~~~~~~~~~

A field is piecewise omnigenous (pwO) when it is omnigenous within each class of
magnetic wells and the classes join compatibly; `Velasco et al. (2024)
<https://arxiv.org/abs/2405.07634v2>`_ introduce the class and `Calvo et al.
(2025) <https://arxiv.org/abs/2505.02546v3>`_ use it to remove the bootstrap
current, and `Velasco et al. (2026) <https://arxiv.org/abs/2603.20125v2>`_ perturb
a quasi-axisymmetric field into one. `Liu et al. (2026)
<https://arxiv.org/abs/2603.12139v1>`_ give a squeezed coordinate map that turns
the condition into a contour fit. With :math:`N=N_{\rm fp}`, set :math:`x=\eta`
on the left branch and :math:`x=2\pi-\eta` on the right, and

.. math::

   D(x)&=(\pi-x)(1-cx),\qquad
   S(x,y)=ax\sin(y+b\sin y),\qquad \kappa=\iota D(x)/N,\\
   \theta_B&=\gamma,\\
   \zeta_{B,L}&=[\pi-S(x,\gamma+\kappa)-D(x)]/N,\\
   \zeta_{B,R}&=[\pi+S(x,-\gamma+\kappa)+D(x)]/N.

The map uses :math:`|\iota|`; a negative :math:`\iota` reads it at
:math:`-\zeta_B`, so a mirror image has the same residual. The mapped angle
:math:`\gamma` is not the field-line label :math:`\alpha=\theta_B-\iota\zeta_B`.
The parameters :math:`(a,b,c)` and the cut :math:`\eta\in[\eta_{\min},2\pi-\eta_{\min}]`
are free variables of the optimization (:ref:`objectives-mapped-pwo`). For mapped field
:math:`\mathcal B_{sij}` on uniform endpoint-free gamma nodes and midpoint eta
nodes, the residual is

.. math::

   r_{sij}=\sqrt{\frac{w_s}{N_\gamma N_\eta}}
     \frac{\mathcal B_{sij}-\overline{\mathcal B}_{sj}}{B_{00,s}},
   \qquad
   f_{\rm map}=\sum_{sij}r_{sij}^2
     =\sum_s\frac{w_s}{B_{00,s}^2}
       \left\langle\operatorname{Var}_\gamma\mathcal B_s\right\rangle_\eta,

with :math:`\sum_s w_s=1` and the live Boozer mean :math:`B_{00,s}>0`, so the
objective is invariant under field rescaling. There is no Jacobian weight: this
is neither a physical-area nor a bounce-time average.

The map is one-to-one on the torus when :math:`\zeta_B` increases along each line
of constant :math:`\theta_B` and the line spans less than one field period; the
code checks both on the nodes, and requires :math:`c<-1/\pi` and a positive
Jacobian. Equal-field points on the two branches are separated by
:math:`\Delta\zeta_B=2D(x)/N`, so a common monotone branch profile gives
field-line-independent bounce separation, the construction behind `Landreman and
Catto (2012) <https://arxiv.org/abs/1112.5725>`_. A small variance alone does not
establish common extrema, complete wells, compatible transitions or radial
action behavior, and it does not certify confinement: pair the residual with a
mirror ceiling, a transform floor and an independent neoclassical (NEO) or particle-tracing check.


.. _confinement-pwo-bootstrap:

Bootstrap current of a pwO field
~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~

In the :math:`1/\nu` regime the parallel bootstrap current is
:math:`\langle j_\parallel B\rangle\propto G_{\rm bs}` times the profile gradients
(`Shaing and Callen 1983 <https://doi.org/10.1063/1.864108>`_; `Nakajima et al.
1989 <https://doi.org/10.1088/0029-5515/29/4/006>`_). With Boozer covariant
components :math:`G` (toroidal) and :math:`I` (poloidal, the enclosed current),
:math:`\xi=\sqrt{1-\lambda B}` and :math:`\langle\cdot\rangle` the flux-surface average,

.. math::

   G_{\rm bs}=-\frac{f_s+\langle uB^2\rangle}{f_t},\qquad
   f_s=\frac{3\langle B^2\rangle}{4}\int_0^{1/B_{\max}}
       \frac{\lambda\langle g_4\rangle}{\langle\xi\rangle}\,d\lambda,

.. math::

   \mathbf B\!\cdot\!\nabla u=-(\mathbf B\times\nabla\psi)\!\cdot\!\nabla B^{-2},\qquad
   \mathbf B\!\cdot\!\nabla(g_4/\xi)=+(\mathbf B\times\nabla\psi)\!\cdot\!\nabla\xi^{-1},

with :math:`u=g_4=0` where :math:`B=B_{\max}`, the global maximum. Quasi-axisymmetry gives
:math:`G_{\rm bs}=G/\iota`, and any omnigenous field gives
:math:`(MG+NI)/(\iota M-N)` (`Landreman and Catto 2012
<https://arxiv.org/abs/1112.5725>`_), which is :math:`-I` for QI. Helander, Geiger and
Maassberg (2011) relate the stellarator bootstrap current to the tokamak value.

`Calvo et al. (2025) <https://arxiv.org/abs/2505.02546v3>`_ evaluate this for a pwO field
whose :math:`B=B_M` region is bounded by two families of contours
:math:`\theta-a_i\zeta=\text{const}`. Writing :math:`\chi_i` for the indicator of
region :math:`i`, the part of :math:`\langle j_\parallel B\rangle` proportional to
:math:`G` is proportional to

.. math::

   \Delta=\sum_i\frac{\langle\chi_i\rangle}{\iota-a_i},

and the enclosed-current part is removed by :math:`I(0)=0`. The bootstrap current
vanishes for arbitrary profiles if and only if :math:`\Delta=0`, which needs
:math:`\iota-a_1` and :math:`\iota-a_2` of opposite sign.

The mapped field of :ref:`confinement-mapped-pwo` has poloidally closed contours and a
bounce length :math:`2D(\eta)/N` independent of the field line, so its :math:`\Delta`
vanishes for every :math:`(a,b,c,\eta_{\min})` and :math:`\iota`. The mapped
target therefore carries zero bootstrap current by construction. The current of an
optimized boundary comes from the unmapped band between the cut contour of one period
and the next, where :math:`B_{\max}` lives. A flat band with
:math:`B=\text{const}` is sufficient for :math:`\Delta=0`, not necessary. With
``BOOTSTRAP_TERM = "band"`` the optimizer adds

.. math::

   r^{\rm band}_{sjk}=\sqrt{\frac{w_b\,w_s}{N_\gamma N_{\rm band}}}
     \frac{B_{sjk}-\overline{B}_s}{B_{00,s}},

the spread of :math:`B` over :math:`N_{\rm band}` nodes per gamma line across the band
(:class:`~vmex.core.pwo.FreeMapProblem`, ``band_weight`` :math:`=w_b`). The price is a
higher edge :math:`\epsilon_{\rm eff}`. Check the current with the finite-collisionality
DKX :math:`\langle j_\parallel B\rangle`, not with the 1/nu geometry alone: a reduced
:math:`G_{\rm bs}` does not by itself guarantee a smaller current at reactor collisionality.


Bounce action
~~~~~~~~~~~~~

:func:`vmex.core.bounce.bounce_action` evaluates the physical-pitch form

.. math::

   \mathcal J_\parallel
   = 2\int_{\ell_1}^{\ell_2}\sqrt{1-\lambda B}\,d\ell

for every complete magnetic well in a sampled field line. The factor two
closes the bounce orbit; multiply by the chosen reference speed for a
dimensional invariant. Crossings and wells retain fixed array shapes, while a
sine-mapped Gauss--Legendre rule removes the square-root singularity at each
bounce point. Invalid slots are NaN and carry explicit absent, marginal,
merged, truncated, and overflow masks.

:func:`vmex.core.bounce.bounce_action_from_boozer` synthesizes field lines from
``booz_xform``-convention harmonics. It uses
:math:`d\ell/d\zeta_B=|G+\iota I|/B`, so pitch values are shared physical
values rather than separately normalized levels. Both entry points support
JIT, forward AD, and reverse AD. Derivatives are defined within a fixed well
topology; marginal and merged masks identify topology changes that an
optimizer must exclude or resolve.

The ``--plot`` polar diagnostic instead holds the normalized trapping class
:math:`\lambda_n` fixed across radius,
:math:`1/\lambda=B_{\min}(s)+\lambda_n[B_{\max}(s)-B_{\min}(s)]`, following
Rodríguez, Helander & Goodman (2024). It plots
:math:`x=s\cos\alpha`, :math:`y=s\sin\alpha`; an omnigenous field therefore
has concentric circular contours. This display convention does not change the
physical-pitch contract of the optimization objectives.

The constructed-QI target
~~~~~~~~~~~~~~~~~~~~~~~~~~~

Because :math:`\mathcal J_\parallel` uniformity is awkward to differentiate,
:class:`~vmex.core.omnigenity.QIResidual` implements a lightweight smooth
surrogate distilled from level-set conditions used by the
*constructed-QI-target* method of Goodman *et al.* (2023). On each surface,
:math:`|B|` is sampled along Boozer field lines
:math:`\theta_B=\alpha+\iota\phi_B` over one field period, and three families of
residual (each an **exact zero of an exactly QI field**) are stacked:

* **Bounce-distance uniformity** (``well_weight``). For every trapping level
  :math:`B^*`, the distance :math:`\delta(\alpha,B^*)` between the two monotone
  branches of the magnetic well, minus its field-line average. This is the
  Cary–Shasharina condition (constant well width at fixed :math:`B^*` across
  field lines) that Goodman's "shuffle" step enforces; the branch envelopes are
  built from smooth running-maximum occupancy integrals so the term is
  differentiable.

* **Extremum alignment** (``extremum_weight``). The per-field-line
  :math:`B_{\min}` and :math:`B_{\max}` minus their field-line averages for
  poloidal closure of the extremal :math:`|B|` contours (Goodman's "align the
  maxima" step; also the flat-:math:`B_{\max}` condition of Dudt *et al.* 2024).

* **Single-well monotonicity** (``squash_weight``). The pointwise distance
  between :math:`|B|` and its monotone branch envelopes, Goodman's "squash"
  distance, which penalizes side wells (more than one magnetic well per period).

Every operation (sigmoid occupancies, running maxima, level-space quadrature) is
smooth or piecewise-smooth, so the residual is jit/grad/jvp-transparent and QI
optimization runs with the exact implicit adjoint, exactly like the QS residual.
These are necessary conditions at finite sampling, not a converse theorem: the
surrogate can be small while the fuller construction remains large.

VMEX keeps the three QI formulations separate:

* :class:`~vmex.core.omnigenity.QIResidual` is the compact level-set objective.
* :class:`~vmex.core.qi.ConstructedQIResidual` applies the fuller smooth
  squash-and-shuffle construction to the same traceable Boozer spectrum. Each well starts at its
  :math:`|B|` minimum; the grid argmin jumps a whole cell as the field moves,
  so the residual is discontinuous there. ``argmin_softness`` replaces it by
  the softmin centroid :math:`\sum_i i\,w_i`,
  :math:`w_i\propto e^{-(b_i-\min b)/\tau}` (circular on a periodic line),
  and reads the branches by linear interpolation, which makes the residual
  continuous; an exactly QI field is still a zero.
* :class:`~vmex.core.qi.JInvariantQIResidual` minimizes the normalized
  dispersion of :math:`\mathcal J_\parallel` pooled over all complete wells,
  field lines, and traced periods at each surface and pitch. Its pitch array
  is supplied in inverse tesla and is shared across surfaces; it is never
  renormalized independently on each field line. Wells are not matched into
  families: two different wells can have distinct actions and produce a
  positive residual even when both actions are independent of :math:`\alpha`.
  Thus this objective alone does not measure within-family omnigenity or
  establish radial drift suppression in a multiwell field.

The action residual excludes cut edge wells but retains complete wells inside
the bounded trace. A pitch block with no complete well on even one sampled field
line, a marginal or merged level, or more wells than ``max_wells`` returns NaN
with a false ``valid_pitch`` flag. This makes a topology error visible instead
of turning it into a favorable zero. The low-level Boozer-spectrum function
accepts cosine and sine harmonics, and so does the equilibrium objective:
:func:`~vmex.core.omnigenity.boozer_spectrum_state` runs symmetric and
``lasym`` states through the same booz_xform kernel and returns ``bmns_b``
alongside ``bmnc_b`` (all-zero in the symmetric case),
which every QI residual above passes through. On a 3-D non-stellarator-symmetric
deck the traceable cosine and sine spectra match the host booz_xform_jax
transform within ``1.1e-4`` and ``1.1e-3`` relative L2 (measured ``1.1e-5``
and ``1.0e-4``), and the QI state
derivative is checked against a finite difference of the same objective.

Maximum-J
~~~~~~~~~~~~~

A maximum-J field satisfies

.. math::

   \left.\frac{\partial\mathcal J_\parallel}{\partial s}
   \right|_{\alpha,\lambda} < 0, \qquad
   s = \frac{\psi}{\psi_{\rm edge}},

where :math:`s` increases from the magnetic axis to the boundary.
:class:`~vmex.core.maxj.MaximumJResidual` evaluates the action at the same
physical pitch and field-line label on adjacent surfaces, pairs complete wells
only when they are reciprocal nearest neighbours, and forms the physical
finite-difference derivative. The least-squares rows use the dimensionless
slope :math:`\psi_{\rm edge}(\partial J/\partial\psi)/J=(\partial J/\partial s)/J`; ``target=0``
penalizes only violations of the condition above, while a negative target
requests a finite margin.

The result also reports the maximum-J fraction of resolved trapped samples,
the fraction meeting ``target``, deep and shallow subsets split at normalized
trapping depth
:math:`(B_{\max}-1/\lambda)/(B_{\max}-B_{\min})=1/2`, and the fraction of
radial-pitch blocks excluded by topology guards. Fractions are uniform over
the supplied pitch samples by default; ``pitch_weights`` accepts user
quadrature weights. These values are not the bounce-time-weighted Maxwellian
phase-space fraction :math:`f_J` defined by Rodríguez and Plunk. That
diagnostic requires radial and pitch integration weighted by the
normalized bounce time.

VMEX carries the VMEC sign convention through the intermediate derivative:
``psi_edge = signgs*phiedge/(2*pi)`` and the ``APHI`` remap sets the half-mesh
``psi_b`` values. Multiplication by ``psi_edge`` then converts ``dJ/dpsi`` to
the outward derivative ``dJ/ds``; reversing the signed-flux convention cannot
turn a central maximum into a minimum.
A nonmonotone flux map, missing or ambiguous well, topology transition, or
well displacement beyond ``match_tolerance`` returns NaN with
``valid_pitch_pair=False``.

Maximum-J remains a separate objective term. Users combine it with any QI,
aspect-ratio, iota, stability, or engineering residual through VMEX's ordinary
composite least-squares interface; no fixed QI-plus-maximum-J weighting is
built into the class. :class:`~vmex.core.maxj.ConstructedMaximumJResidual`
evaluates the same radial action condition after Goodman's smooth
squash-and-shuffle construction. It is the continuation target analogous to
the published :math:`g_J`: it establishes a favorable direction without
asking a local optimizer to cross actual-well topology changes. The final
:class:`~vmex.core.maxj.MaximumJResidual` remains the physical certificate.

Drift surfaces
~~~~~~~~~~~~~~

Maximum-J is a local statement about :math:`\partial J/\partial s`. The
global statement is that bounce centres stay inside the plasma. For positive
charge in :math:`\mathbf B=\nabla\psi\times\nabla\alpha`, the bounce-centre
motion of a trapped particle of fixed pitch is

.. math::

   \frac{ds}{dt} = \frac{1}{\tau}\frac{\partial J}{\partial\alpha},
   \qquad
   \frac{d\alpha}{dt} = -\frac{1}{\tau}\frac{\partial J}{\partial s},

with :math:`\tau` the bounce time and the dimensionless time
:math:`t = t_{\rm phys}\,m v^2/(Z e\,\psi_{\rm edge})`; the opposite charge or
orientation reverses the direction of travel and leaves the curves unchanged
(W. Sengupta, A. Bhattacharjee and S. Buller, "Symmetry-agnostic stellarators
for collisionless confinement", arXiv:2608.20042 (2026), Eq. (4)). The ratio
of the two equations is the action-transport law :math:`dJ/d\alpha=0`, so
orbits follow contours of :math:`J(s,\alpha)`: the drift surfaces. An orbit
that reaches :math:`s=1` is a lost particle.

:func:`~vmex.core.maxj.drift_surfaces_from_boozer` samples :math:`J` and
:math:`\tau` on the Boozer surfaces and a uniform :math:`\alpha` grid. On each
traced line it keeps the deepest usable well that starts within one field
period of the first, because later wells belong to other field-line labels.
:func:`~vmex.core.maxj.drift_orbits` fits the samples with a Fourier series in
:math:`\alpha` times a polynomial in :math:`s` and integrates the equations
with fixed-step RK4. Everything is ``jnp``, so the largest orbit radius
``s_max`` and the conservation of :math:`J` along each orbit are
differentiable functions of the Boozer spectrum. The field-line trace must
close a poloidal transit: the default ``num_periods=12`` covers
:math:`\iota \gtrsim n_{fp}/12`; a shorter trace leaves :math:`J` undefined
and the orbit NaN.

:class:`~vmex.core.maxj.DriftConfinementResidual` turns this into an
objective. For every physical pitch, launch radius :math:`s_0` and launch
label, it integrates one orbit for a fixed physical window and returns the
reach

.. math::

   R = \tanh\frac{\max(\hat s - s_0,\,0)}{1 - s_0},

where :math:`\hat s` is a log-sum-exp smooth maximum of the orbit radius. The
smooth maximum overshoots the true maximum by up to :math:`\ln n_t/k` over
:math:`n_t` orbit samples with sharpness :math:`k`, so a drift surface that
stays on its flux surface has a small constant floor instead of zero; one
that touches the LCFS has a reach of about 0.76. Its weighted mean over pitches and orbits
(``gamma_w``) is a smooth version of the reach proxy :math:`\Gamma_W` of
arXiv:2608.20042. Orbits whose launch point has no trapped well are passing
particles and contribute nothing. The optional ``excursion_weight`` adds weak
rows on the spread of :math:`J` along each surface relative to its radial
slope; they need no orbit integration. The bounce-averaged model has no
finite orbit width, so keep :math:`s_0` well inside the plasma and check the
result with guiding-centre tracing. ``drift_surfaces.py`` shows the orbits of
a quasi-axisymmetric equilibrium and the gradient of ``s_max``.

``QI_maxJ_continuation.py`` starts from the bundled ``nfp = 3`` QI
equilibrium, retains a magnetic-well target, and ramps a negative slope
margin in the actual field. Its research ladder recomputes a common physical
pitch once after the weak stage and freezes it throughout the remaining
stages, and its final stage lengthens the field-line trace and increases the
number of field-line labels, preventing a short trace from aliasing a visibly
non-omnigenous result; the five-minute default runs the middle stage alone at
the seed's pitch. The script raises if the incoming wells cannot be resolved
at that pitch.
The final ``plot_wout(..., j_pitch=pitch)`` call passes that same pitch to the
polar :math:`J(\alpha,s)` panel. The panel shows :math:`J` on the sampled
pitch, surfaces, and field-line labels.

.. _confinement-qi-fidelity:

Metric fidelity: report the wout-based residual
~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~

The traceable :class:`~vmex.core.omnigenity.QIResidual` is built for inexpensive
*gradient flow*, not for *labeling* a configuration. Its level-space envelopes
and finite sampling can report values well below an independent construction.
Use :class:`~vmex.core.qi.ConstructedQIResidual` for production optimization,
with reduced sampling only when its ranking has been checked against the
default resolution. When quoting "how QI is this equilibrium?", also evaluate
the wout/Boozer-based
:func:`~vmex.core.qi.quasi_isodynamic_residual_from_wout` on the written
``wout``. Always report the surfaces and sampling because an outer-surface
total is not numerically interchangeable with a core-to-edge total.


Ideal MHD stability: Mercier and the magnetic well
--------------------------------------------------

Mercier criterion
~~~~~~~~~~~~~~~~~~

The Mercier criterion is the ideal-MHD stability condition for localized
interchange modes resonant on a rational surface, the toroidal generalization
of the Suydam criterion. Following Glasser–Greene–Johnson, the surface is
Mercier-**stable** where

.. math::

   D_{\mathrm{Merc}} = D_{\mathrm{shear}} + D_{\mathrm{well}}
                     + D_{\mathrm{curr}} + D_{\mathrm{geod}} > 0 ,

a decomposition into four flux-surface integrals with distinct physical origin.
:func:`~vmex.core.nyquist.mercier_and_jxb` ports VMEC2000 ``mercier.f`` term
for term (with :math:`{}' \equiv d/d\psi`, :math:`p` the pressure,
:math:`\iota` the transform, :math:`V'` the differential volume, and
:math:`I_\varphi` the enclosed toroidal current):

.. list-table::
   :header-rows: 1
   :widths: 24 20 56

   * - term
     - sign
     - origin
   * - :math:`D_{\mathrm{shear}} = \tfrac14(\iota')^2`
     - :math:`\ge 0`
     - magnetic shear (always stabilizing)
   * - :math:`D_{\mathrm{well}}`
     - either
     - pressure gradient :math:`\times` magnetic well :math:`V''`
   * - :math:`D_{\mathrm{curr}}`
     - either
     - parallel-current / kink drive :math:`\propto \iota'`
   * - :math:`D_{\mathrm{geod}}`
     - :math:`\le 0`
     - geodesic curvature (always destabilizing)

The well term carries the sign of :math:`p'\,(V'' - p'\langle\cdots\rangle)`:
with the pressure decreasing outward (:math:`p'<0`), a magnetic well
(:math:`V''<0`, volume that decreases toward the edge) is stabilizing. The
geodesic term is a manifestly non-positive Schwarz-inequality remainder. Because
the individual pieces involve radial derivatives of surface averages, the two
surfaces nearest the axis and the edge carry the usual numerical noise; a
practical objective penalizes ``min(DMerc[2:-1], 0)``. ``vmex`` exposes the
reporting profile as :func:`~vmex.core.optimize.d_merc`, evaluated through the
parity-proven wout engine.  The live-state counterpart
:func:`~vmex.core.stability.d_merc_state` is a pure-JAX port of the same
``jxbforce.f``/``mercier.f`` path for ``jit``/AD use and agrees with the wout
profile to floating-point round-off.  For optimization,
:func:`~vmex.core.stability.mercier_stability_residual` excludes ``[0:2]``
and the edge and returns
``smoothing * softplus((margin - DMerc) / smoothing)``; targeting it to zero
penalizes unstable (negative) ``DMerc`` with a smooth gradient.  At finite
``smoothing`` the residual is positive, rather than exactly zero, on stable
surfaces but decays exponentially with the stability margin.  Both profile
lanes retain VMEC's near-axis and edge limitations.  Both support
``lasym = True``: the asymmetric lane carries the sine-parity content through
the ``jxbforce.f`` parity-split filter and the full-theta surface integrals,
and is validated per-term against live VMEC2000 (below).

For a vacuum equilibrium, :math:`p'=0` makes :math:`D_{\rm well}` exactly
zero; VMEX does not add a pressure floor. The reported Mercier index can still
contain shear, current, and geodesic terms. In the additional current-free
limit it reduces to :math:`D_{\rm shear}=S^2/4`, so a positive vacuum value is
a mathematically defined shear result, not a finite-beta interchange margin.

Parallel current and resistive interchange
~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~

:func:`~vmex.core.stability.jdotb_state` exposes the same full-mesh
``jdotb = <J.B>`` profile that VMEC2000 computes in ``jxbforce.f``, but as a
pure-JAX function of the converged state.  Its WOUT normalization and
extrapolated axis/edge entries are unchanged, so it can be used directly as
an implicit-differentiation current objective. This is a direct port of the
``jxbforce.f`` current reconstruction, distinct from the cheaper
``bootstrap.vmec_j_dot_B`` force-balance identity used by the Redl mismatch.
For optimization, :func:`~vmex.core.stability.jdotb_residual` selects
``jdotb[2:-1]`` to exclude the usual axis/edge entries.
This lane supports ``lasym = True``.  A converged finite-pressure,
up-down-asymmetric tokamak agrees with live VMEC2000 to ``1.52e-3`` relative
over ``[2:-1]``; its regression gate is ``2e-3``.

Assuming the ideal prerequisite :math:`D_{\rm Merc}>0`, the
Glasser--Greene--Johnson necessary condition for local resistive interchange
stability is :math:`D_R \leq 0`.  In the VMEC Mercier normalization, with
:math:`S=d\iota/d\Phi` and
:math:`D_{\rm shear}=S^2/4`, the Landreman--Jorge relation (J. Plasma
Phys. 86, 905860510 (2020), eq. (5.6); :math:`D_R` and :math:`H` are
their eqs. (5.1) and (5.4)) is

.. math::

   D_R = -D_{\rm Merc}
       + \frac{(H-S^2/2)^2}{S^2},\qquad
   H=S\left(t_{JB}-\frac{\langle\mu_0J\cdot B\rangle}
                              {\langle B^2\rangle}t_{BB}\right).

:func:`~vmex.core.stability.glasser_d_r_state` reuses the traceable Mercier
surface integrals and the VMEC-consistent ``jdotb/bdotb`` averages to evaluate
this expression.  Exact zero-shear entries are set to zero because the
criterion is undefined there; a positive ``shear_epsilon`` provides a smooth,
explicit regularization for optimization.  The
:func:`~vmex.core.stability.glasser_stability_residual` helper selects
``D_R[2:-1]`` and smoothly penalizes values above ``-margin``; it defaults to
``shear_epsilon=1e-8`` so zero-shear optimization seeds remain finite.
It must be combined with ``mercier_stability_residual`` so an
ideal-Mercier-unstable surface is never accepted based on :math:`D_R` alone.
After optimization, use ``mercier_shear_state`` to verify
``abs(S) >> shear_epsilon`` on every target surface; regularization makes the
numerics finite but cannot establish GGJ stability at zero shear.
For a pressure-free, current-free equilibrium, :math:`H=0` and
:math:`D_{\rm Merc}=S^2/4`, hence the expression above gives :math:`D_R=0`.
Small reconstructed departures from zero reflect finite-resolution
cancellation; a zero-beta force-free equilibrium with parallel current may
retain nonzero current and geodesic contributions. Vacuum :math:`D_R` is
therefore not a pressure-driven stability margin.
VMEC2000 does not write ``D_R`` itself.  A live `DCON/GPEC
<https://github.com/PrincetonUniversity/GPEC>`_ evaluation independently
reproduces the symmetric VMEC normalization at ``ns=51`` (``D_I`` maximum
absolute difference ``9.10e-4`` and ``D_R`` ``8.63e-5`` over normalized
poloidal flux ``[0.1, 1)``); ``tests/test_stability.py`` holds the two to
that reference within ``1e-3`` and ``1e-4``.

LASYM scope.  ``mercier.f`` integrates real-space fields over the full
theta interval with the uniform lasym weights and the ``jxbforce.f`` inputs
carry both parity channels, so VMEC2000 anchors the asymmetric lane.
The analysis weight is ``1/(nzeta*(ntheta2-1))`` over the half-interval
reduced grid in both symmetry modes, which is the physical-scale norm VMEX
uses.  On the bundled up-down-asymmetric deck, raised to finite pressure by
the stability fixture (the shipped deck has ``AM = 0``, so ``DWell`` vanishes
identically on it), :func:`~vmex.core.stability.d_merc_state` reproduces the
golden VMEC2000 ``DMerc`` profile to ``1.6e-4`` scale-relative (gate
``2e-3`` per element; ``DGeod`` ``3.2e-3`` against ``5e-3``, ``<J.B>``
``1.5e-4`` scale-relative) with full interior sign agreement, and an independent NumPy reconstruction of the ``mercier.f``
integrals from the wout Fourier tables (both parities) reproduces the same
profiles at the few-percent reconstruction class for VMEX and VMEC2000
alike.  For LASYM :math:`D_R` no external oracle exists (the DCON
comparison above is symmetric-only, and its asymmetric ``H`` remained
sensitive near marginality): the asymmetric
:func:`~vmex.core.stability.glasser_d_r_state` is validated by
internal consistency — the exact GGJ identity applied to the
VMEC2000-anchored LASYM ``DMerc`` and the independently validated
``jdotb``/``bdotb`` averages — not by a DCON anchor, and near-marginal
asymmetric :math:`D_R` values inherit the corresponding sensitivity.

Magnetic well
~~~~~~~~~~~~~~

The dominant stabilizing ingredient of :math:`D_{\mathrm{well}}` (the sign of
:math:`V''(s)`) is also useful on its own as a cheap, fully traceable proxy.
The ``--plot`` summary shows this dimensional derivative directly, labeled
:math:`V''(s)` (magnetic well), and aligns its zero with the stability-index
axis. Negative values denote a well and positive values a hill.

The separate ``*_stability.png`` figure retains the full Mercier
decomposition and exposes the pressure-gradient dependence more directly.
For a trial pressure derivative :math:`p'`, with geometry and current frozen,
it evaluates

.. math::

   D_{\mathrm{well}}(p') = p'\left(V''-p'T_{pp}\right)T_{bb},\qquad
   D_{\mathrm{Merc}}(p') = D_{\mathrm{Merc},0}-D_{\mathrm{well},0}
     +D_{\mathrm{well}}(p'),

and :math:`D_R(p')=D_{R,0}+D_{\mathrm{well},0}-D_{\mathrm{well}}(p')`.
The plot reports :math:`\min_s D_{\mathrm{Merc}}` and
:math:`-\max_s D_R`, so positive values are favorable for both criteria. It
rescales the WOUT pressure shape to trial volume-average beta; because a
vacuum WOUT contains no such shape, that case is explicitly labeled and uses
:math:`p(s)\propto1-s`. This is a coefficient-level sensitivity diagnostic,
not a finite-pressure stability certificate: geometry, Shafranov shift,
transform, and current respond to pressure, so selected beta points must be
re-solved before drawing a stability conclusion.

:func:`~vmex.core.optimize.magnetic_well` returns the finite-difference
vacuum-well measure

.. math::

   W = \frac{V'(0) - V'(1)}{V'(0)},

with :math:`V'=dV/ds` extrapolated from the half-mesh differential volume
:math:`vp` (VMEC ``bcovar.f``). Positive :math:`W` means :math:`V'` decreases
outward (a magnetic well, favorable for interchange stability) matching
simsopt's ``vacuum_well``. Being a pure
``(equilibrium_state, solver_context)`` function it carries
exact implicit gradients and is a cheaper Mercier-adjacent target. Near-axis
analytic context for both measures is in Landreman–Jorge (2020) and
Kim–Jorge–Dorland (2021); see :doc:`/project/references`.

Ideal ballooning
~~~~~~~~~~~~~~~~~

Interchange stability bounds only the :math:`n\to\infty`, radially-localized
limit. The complementary *ballooning* limit — high toroidal mode number,
extended along the field line — is provided by :mod:`vmex.core.stability`
as a fully differentiable eigenvalue objective (a JAX port of the COBRA
solve in the Gaur *et al.* formulation). It solves the self-adjoint
field-line ODE eigenproblem

.. math::

   \frac{d}{d\eta}\!\Bigl(g\,\frac{dX}{d\eta}\Bigr) + c\,X = \lambda\,f\,X,
   \qquad X(\pm\eta_b)=0,

along the straight-field-line angle :math:`\eta`, where :math:`g` is the
line-bending term, :math:`c` the pressure/curvature drive, and :math:`f>0` the
inertia; :math:`\lambda = (\gamma a_N/v_A)^2 > 0` flags instability.
**Discretization.** The three-point stencil on a uniform grid of step
:math:`h` turns the ODE into a symmetric tridiagonal eigenproblem whose
largest eigenvalue has error :math:`a h^2 + O(h^4)`. VMEX solves it on the
grid and on its every-other-point subgrid and returns
:math:`(4\lambda_h - \lambda_{2h})/3`, the Richardson step COBRA also takes
(Sanchez *et al.* 2000). The coefficients oscillate along the line with the
toroidal harmonics, about :math:`n_{fp} N/\iota` times per poloidal turn,
so the extrapolation needs the grid to resolve them: on the bundled QA seed
(:math:`n_{fp}=2`, :math:`\iota\approx0.42`) 32 points per turn read
:math:`\lambda` 13 % low and 64 points 3 % low, while the extrapolation from
128 points per turn is within 0.4 % of the converged value. The default
``npoints=1281`` over :math:`\eta\in[-20\pi,20\pi]` is 64 points per turn; raise it
for that accuracy. The domain matters more than the grid: a low-shear mode
spreads over many turns, and five turns read the unstable band of the DSHAPE
tokamak up to 84 % low, twenty within 2 %
(:doc:`ideal-mhd-stability`). A stable line tends to
:math:`\lambda\to0^-` as the domain grows, so thresholds should not sit just
below zero.

**Radial derivatives.** Geometry spectra live on the full radial mesh,
:math:`\iota` and :math:`p` on the half mesh. Each is read at the requested
:math:`s` from the degree-4 polynomial through its five nearest nodes, so
any :math:`s\in(0,1)` can be evaluated and the same surface is compared
across radial grids. The second radial derivative enters :math:`\nabla|B|`,
and :math:`\lambda` is sensitive to it: with three-point differences, as in
COBRA, the eigenvalue on the QA seed at ``ns = 71`` is 2–6 % low, and the
three-point value extrapolated from stencils :math:`h_s` and
:math:`2h_s` agrees with the five-point value to 0.3 %.

**Reductions.** At fixed :math:`(\alpha,\zeta_0)`, :math:`\lambda(s)` is
rough: as :math:`\iota` changes, a long field line samples the field
periods at different phases, and on the QA seed :math:`\lambda` at
:math:`\alpha=0` changes sign twice between :math:`s=0.80` and
:math:`0.83`. The maximum over a dense set of lines and ballooning
parameters is the smooth, convergent quantity: it agrees within 5 % between
``ns = 41`` and ``101``. :func:`~vmex.core.stability.ballooning_residual`
returns one row :math:`\max(\lambda-\lambda_0,0)` per line (Gaur *et al.*
2025; DESC's ``BallooningStability``), and
:func:`~vmex.core.stability.ballooning_growth_rate` the hard maximum. The
usage recipe is in :doc:`/reference/objectives`.


Bootstrap current (Redl)
------------------------

The self-consistent parallel current a stellarator generates from its own
pressure gradient — the bootstrap current — sets the achievable :math:`\beta`
and, in a QI device, must be kept small. :mod:`vmex.core.bootstrap`
provides a differentiable evaluation and a self-consistency loop (reproducing
Landreman–Buller–Drevlak, arXiv:2205.02914).

Two independent estimates of :math:`\langle\mathbf J\cdot\mathbf B\rangle` are
compared. The **equilibrium** value follows from the exact MHD identity

.. math::

   \langle\mathbf J\cdot\mathbf B\rangle(s) =
   \frac{\langle B^2\rangle\,I'(s) + \mu_0\,I(s)\,p'(s)}{2\pi\,\psi_a},
   \qquad I(s) = \mathrm{signgs}\,\frac{2\pi}{\mu_0}\,\mathrm{buco}(s),

(:func:`~vmex.core.bootstrap.vmec_j_dot_B`). The **kinetic** value is the
Redl *et al.* (2021) analytic closure
(:func:`~vmex.core.bootstrap.j_dot_B_redl`), a fit in the effective trapped
fraction :math:`f_t` and the Sauter collisionalities, with the quasisymmetry
isomorphism :math:`\iota\to\iota-\mathrm{nfp}\,\mathrm{helicity\_n}` applied as
in simsopt. The kinetic prefactor uses the signed flux
``psi_edge = signgs * phi(1) / (2*pi)``, where ``phi`` is the WOUT toroidal
flux. Reversing the poloidal coordinate reverses both ``signgs`` and
:math:`\iota`, leaving the axisymmetric bootstrap current invariant.
Here :math:`s=\Phi/\Phi_{\rm edge}` is normalized toroidal flux. For a
nonuniform ``APHI`` profile it differs from the uniform VMEC mesh label.
The state calculation uses the stored half-mesh flux. The WOUT calculation
uses ``phi`` on the full mesh and cubic Hermite interpolation with ``phipf``
at the midpoints. These flux labels can differ at finite resolution since
WOUT integrates the half-mesh flux derivative by the midpoint rule.

The equilibrium current uses nonuniform three-point derivatives in flux
with one-sided differences at the endpoints. The Picard iteration interpolates
the pressure derivative onto a uniform flux grid before fitting the current
profile. Explicit trapped-fraction surfaces use normalized flux, while the
default output retains the native full mesh for WOUT export.
For example, with ``APHI = 0.5, 0.5``, the row at mesh label :math:`x=0.5`
lies at flux :math:`s=(x+x^2)/2=0.375`. Request ``surfaces=[0.375]`` to
sample that location. Passing ``setup.s_full`` explicitly instead requests
uniformly spaced fluxes. Even at matched locations the native and explicit
values can differ at finite resolution because one interpolates in the mesh
label and the other in flux.

The trapped fraction itself uses the singularity-removing
substitution :math:`y=\sqrt{1-\lambda B_{\max}}` in

.. math::

   f_t = 1 - \tfrac34\langle B^2\rangle
         \int_0^{1/B_{\max}}\!
         \frac{\lambda\,d\lambda}{\langle\sqrt{1-\lambda B}\rangle},

evaluated with fixed-order Gauss–Legendre quadrature so the whole chain stays
differentiable. :func:`~vmex.core.bootstrap.trapped_fraction_from_state`
evaluates the radial profile directly from a converged state; every VMEX WOUT
stores the same full-mesh result as ``vmex_trapped_fraction``. A QI axis with
finite :math:`B_0(\varphi)` mirror ratio therefore has a finite trapped
fraction rather than an imposed zero. Their normalized mismatch is the residual
:class:`~vmex.core.bootstrap.RedlBootstrapMismatch` (the exact formula and
the finite-beta profile conventions are in :doc:`/reference/objectives`); driving it to
zero, optionally with ``current_dofs`` freed, yields a current profile
consistent with the plasma the equilibrium describes.

Effective ripple
----------------

The Nemov effective ripple is the geometric coefficient that sets the
low-collisionality :math:`1/\nu` transport scale,
:math:`D_{11}\propto\epsilon_{\mathrm{eff}}^{3/2}/\nu`; the functions return
:math:`\epsilon_{\mathrm{eff}}^{3/2}` (NEO's ``epstot``), and
:math:`\epsilon_{\mathrm{eff}}` is that value to the power 2/3.  NEO_JAX evaluates
Nemov's bounce integrals (Phys. Plasmas 6, 4622 (1999), in the form of Unalmis
et al. eq. 2.12 and ``desc.compute._neoclassical``) along Boozer field lines
with exact bounce points, so the value is a smooth function of the equilibrium
that is differentiable in forward and reverse mode through the implicit solve:

.. code-block:: python

   import vmex as vj

   eps_3_2 = vj.epsilon_effective_3_2_from_state(
       equilibrium.state, equilibrium.runtime, surfaces=[0.25, 0.5, 0.75])
   # from a file: vj.epsilon_effective_3_2_from_wout(wout, surfaces=[...])

The value is interpolated linearly in ``s`` between the two half-mesh rows
that bracket each surface (never snapped to the nearest row).  The resolution is a
:class:`neo_jax.RippleBudget`; the default is within 1 % of a
budget three times larger on six boundaries and a QI spectrum, and fewer than
16 field lines can be 5 to 12 % off.  Against NEO_JAX at a very fine resolution the value
agrees to 0.04 to 0.3 % on non-quasi-symmetric configurations, and with Fortran
xneo and with DESC at converged resolution to 0.2 to 3 % (DESC includes the pressure term of the
geodesic curvature, so it is compared on vacuum fields only).  NEO's
default-resolution values (``theta_n=32``) are limited by spline noise below
:math:`\epsilon_{\mathrm{eff}}^{3/2}\sim10^{-5}`: a good QA, such as the
``LandremanPaul2021_QA_lowres`` deck, has :math:`\epsilon_{\mathrm{eff}}^{3/2}
\approx 10^{-8}`, which the bounce integrals and a very fine NEO run agree on.
The value assumes force balance: for near-omnigenous fields it needs the equilibrium solved to ``ftol`` 1e-12 or
tighter.  On the nfp = 4 QI deck (s = 0.49) the effective ripple is :math:`\epsilon_{\mathrm{eff}}^{3/2}` = 3.4e-3,
1.4e-3, 5.2e-4, 4.81e-4, 4.80e-4 for ``ftol`` 1e-6, 1e-8, 1e-10, 1e-12, 1e-14, so 1e-10 is 8 % high and 1e-12 is 0.3 % high.
The Fortran-faithful NEO_JAX integrator is also what :func:`~vmex.core.neoclassical.screen_transport` uses, as the
independent forward screen that accepts or rejects candidates in the pwO
examples.

Fast-ion confinement proxies
----------------------------

Ripple wells let trapped energetic particles drift radially: where the
contours of the second adiabatic invariant :math:`J(s,\alpha,\lambda)` cross flux
surfaces, trapped ions can drift towards the edge. The local inclination
alone does not determine whether or when they reach it.  The bounce-averaged drifts are derivatives of :math:`J`: the radial
drift is :math:`\partial_\alpha J` and the poloidal precession is
:math:`\partial_s J`.  In Boozer coordinates a field line is
:math:`\theta=\alpha+\iota\varphi`, :math:`\mathrm dl=(G+\iota I)\,\mathrm d\varphi/B`,
and with :math:`\hat G=G+\iota I` and
:math:`w=(1-\lambda B/2)/\sqrt{1-\lambda B}`

.. math::

   \partial_\alpha J=-\hat G\int w\,\frac{\partial_\theta B}{B^2}\,\mathrm d\varphi,\qquad
   \partial_s J=\hat G'\int\frac{\sqrt{1-\lambda B}}{B}\,\mathrm d\varphi
   -\hat G\int w\,\frac{\partial_sB+\iota'(\varphi-\varphi_c)\,\partial_\theta B}{B^2}\,\mathrm d\varphi ,

so both follow from the Boozer spectrum of :math:`|B|` on neighbouring surfaces
and :math:`\iota, G, I` (:func:`neo_jax.fastion.fast_ion_proxies`, five rows and a
quartic radial fit; no :math:`\lambda` angle, metric or pointwise tangency factor).
The shear term is secular along a line; it is referenced to the midpoint
:math:`\varphi_c` of each well, the derivative at fixed position of the well on
the surface, so it stays bounded as the line lengthens.  Velasco et al., Nucl.
Fusion 61, 116059 (2021), eq. 14 define :math:`\gamma_c^*=\frac2\pi\arctan(\partial_\alpha
J/|\partial_sJ|)` and

.. math::

   \Gamma_c=\frac{\pi}{4\sqrt2}\left\langle\int_{1/B_{\max}}^{1/B}\!\mathrm d\lambda\,
   \frac{B}{\sqrt{1-\lambda B}}\,\gamma_c^{*2}\right\rangle,\qquad
   \Gamma_\alpha=\frac12\left\langle\int\!\mathrm d\lambda\,\frac{B}{\sqrt{1-\lambda B}}\,
   H\big((\alpha_{out}-\alpha)v_\alpha\big)H\big((\alpha-\alpha_{in})v_\alpha\big)\right\rangle

(eqs. 16 and 25; Nemov et al., Phys. Plasmas 15, 052501 (2008), eq. 61 is the
real-space version).  :math:`\Gamma_\alpha` counts the orbits whose precession
meets an outward superbanana (:math:`\gamma_c^*>0.2`) before an inward one and
is bounded by the trapped fraction; ripple wells are ignored as in the paper.
Each well is an event at its own poloidal position
:math:`\theta=\alpha+\iota\varphi_{mid}` (a period label would jump by
:math:`2\pi\iota/N_{fp}` when a well midpoint crosses a period boundary),
present with its smooth window weight and outward or inward through smoothstep
thresholds of half-width 0.2 around :math:`\gamma_c^*=0.2` (zero below 0 and
above :math:`-0.4` respectively, so an omnigenous field loses nothing).  Events
are deposited as mass with cubic B-spline weights on a periodic :math:`\alpha`
grid. At the reference budget of 16 lines and four transits, the survival
probability for a bin of mass :math:`m` is :math:`e^{-5m}`. Then
the probability that the first event met going up or down in :math:`\alpha` is
outward follows from the competing hazards; each well mixes the two directions
with its own smooth precession direction.  Averaging :math:`\gamma_c^*` per bin
before thresholding would make any sliver of a well a full-strength event, so the
value would jump between nearby fields; the hazard form avoids that.  The residual rows of
:class:`~vmex.core.fastion.GammaC` and :class:`~vmex.core.fastion.GammaAlpha`
are the values per surface, so the cost is the weighted sum of squares.
Neither is a loss law (Velasco et al. validate :math:`\Gamma_\alpha` as the
predictor; Bader et al. and Paul et al. document the imperfect correlation of
such proxies with measured losses).  The smoothed :math:`\Gamma_\alpha` depends on the
half-width of the threshold, because many wells sit just below
:math:`\gamma_c^*=0.2`.  On the bundled decks at
:math:`s\approx0.5`, half-widths 0.2 / 0.1 / 0.05 / 0.02 give 0.207 / 0.178 / 0.165 / 0.158
on ``nfp4_QH_finite_beta``, 0.232 / 0.239 / 0.223 / 0.162 on ``nfp2_QI`` (no limit
reached) and 1.8e-3 / 6.9e-4 / 7.0e-4 / 6.9e-4 on ``LandremanPaul2021_QA_lowres``.

**Numerics.**  Each line is a Hermite cubic (exact derivative data from the
Boozer series) split at its stationary points into monotone pieces, so bounce
points are exact roots (the effective-ripple primitives of
:mod:`neo_jax.ripple`).  The pitch integral is split at the critical levels of
each line, plus equispaced panels. Version 1.3.2 cuts each well at up to
two internal stationary points. A large merged well can contain additional
near-singular humps. With a kernel supporting ``n_split=None``, every
interior stationary point starts another quadrature piece. Each piece
takes a sine-mapped Gauss rule. Sum the integrals over the parent well
before computing a drift angle. The well integrals are evaluated on the
panel nodes and interpolated to a dense rule on which :math:`\gamma_c^2` (which
has narrow resonances where :math:`\partial_sJ` vanishes) is integrated.  The
panel edges move with the field on regular branches. For :math:`\Gamma_\alpha` the panels are bounded by the critical levels
of every line.  The kernel's drift integrals are checked against finite
differences of :math:`J` itself in NEO_JAX's ``tests/test_fastion.py``.

**Comparing budgets.** Record the installed NEO_JAX version and
``FastIonBudget``. In 1.3.2 the event mass is a sum over samples. With
``normalize_exposure=True`` in kernels providing that option, the mass
is scaled by :math:`64/(N_{\rm lines} N_{\rm transits})` before the
exponential. Changing the bin count still changes the angular smoothing.
Compare both signs of a perturbation at several steps on the same flux
row. Check line and pitch resolution separately from the well quadrature.
The gradient warning remains in place.

**Where they are not defined.**  Both proxies average over field lines and assume that
the lines sample the surface, so that each meets the surface maximum of :math:`|B|`.
At :math:`\iota` near zero a line stays near one poloidal angle and the proxies are not
defined: on the ``nfp2_QA`` seed (:math:`\iota\approx10^{-10}`) the lines trap a fraction
0.013 of the orbits against :math:`\langle\sqrt{1-B/B_{\max}}\rangle=0.36` (Velasco et al.
eq. 24), and shifting the poloidal origin by 0.1 drops :math:`\Gamma_\alpha` from 6.3e-3 to 0.
On concrete data :func:`~vmex.core.fastion.fast_ion_from_state` and
:func:`~vmex.core.fastion.fast_ion_from_wout` raise when the trapped fraction on the lines
is below half of eq. 24, and warn below 90 %: lines that are too short miss part of the
trapped orbits (0.98-1.00 of eq. 24 on the bundled tokamak, QA, QH and QI decks, 0.90-0.96
on ``li383_low_res`` and 0.83-0.94 on ``basic_non_stellsym_pressure`` at two or three
transits).  They also raise on non-finite Boozer tables or results.  Inside a trace the
values are not checked.

**Definitions elsewhere.**  Nemov's :math:`\gamma_c` multiplies the poloidal
drift by :math:`|\nabla\rho|\Vert e_\alpha\Vert` at the lowest point of each well,
which jumps between the dips of a well with several nearly equal ones (every
quasisymmetric field has them); and it is a real-space ratio, independent of
the angle gauge, whereas :math:`\partial_sJ` at fixed :math:`\alpha` depends on it.  DESC's ``Gamma_c Velasco`` is the
literal line integral of the poloidal drift with a secular shear term that
drives the value to zero as the line lengthens; DESC's ``Gamma_c`` is Nemov's.
No DESC number is quoted because neither is this quantity.
Near a quasisymmetric optimum :math:`\Gamma_c` is proportional to the
quasisymmetry error (the superbanana resonances have area
:math:`\propto|\partial_\alpha J|`), so it has a cusp there: finite differences
should be taken away from the exact optimum.

**Gradients.**  Reverse mode through the implicit solve needs a tight forward
solve and a tight adjoint (``forward_ftol=1e-14``, ``adjoint_tol=1e-13``): the
state cotangent of these proxies is large against an O(1) response, and the
default adjoint tolerance left a 30 % error on the nfp 2 ellipse (1.24 against
1.79 at ``adjoint_tol=1e-13``, frozen-path value 1.85).

On ``nfp4_QH_warm_start`` (:math:`s=0.48`, ``rbc[ntor + 1, 1]``, the test budget) the
reverse-mode :math:`\Gamma_c` derivative is 0.683 and re-solved central differences
give 0.83, 0.99 and 0.75 at steps of 1e-4, 3e-5 and 1e-5.  The chain through the
solve is exact: reverse mode equals the kernel gradient times the finite-difference
Boozer tangent to five digits.  The kernel value has bumps of about 5e-4 relative
along that tangent over coefficient changes of 3e-5, so differences at those steps
do not measure the local slope; at the default budget the kernel gradient (0.694)
matches central differences at a step of 3e-6 (0.693).  Through the solve at the default
budget the re-solved differences at 3e-6 give 0.6928 against reverse mode 0.6942 for
:math:`\Gamma_c` and -4.398 against -4.269 for :math:`\Gamma_\alpha` (-4.907 at 1e-5);
``tests/test_fastion.py`` checks both at that step.  This agreement is with the value at
64 nodes per piece of a well; on finer grids the slopes differ by up to a factor of two
for :math:`\Gamma_c` and change sign for :math:`\Gamma_\alpha`
(:ref:`measured slopes <fast-ion-gradient-resolution>`).

.. _confinement-resolution:

Resolution and cost of the metrics
----------------------------------

Every metric above has resolution knobs, and the cost of one objective
evaluation plus its Jacobian scales with them. The settings below were chosen
by comparing each against a converged reference on 39 optimized vacuum
equilibria (20 QI runs and 19 pwO runs, ARIES-CS scale, 0.1 % to 100 % alpha
loss) and on two sets of ten random boundary perturbations of a QH
(``nfp4_QH_finite_beta``) and a QI (``nfp2_QI``) deck, which are the
near-equal candidates an optimizer actually compares. "Rank" is the Spearman
coefficient over the equilibria of a set; "error" is the median relative
difference from the reference. Alpha losses are 2000 fusion alphas born at
:math:`s = 0.25` and traced for 10 ms (binomial standard error 0.2 to 1 %).

.. list-table:: Settings that rank like the converged reference
   :header-rows: 1
   :widths: 16 32 32 20

   * - Metric
     - Optimization loop
     - Acceptance or report
     - Rank, error (loop)
   * - :class:`~vmex.core.pwo.MappedPwOResidual`
     - ``mboz=nboz=8``, ``oversample=1``, ``ngamma=neta=16``
     - ``mboz=nboz=16``, ``oversample=2``, 32 x 32 (the examples)
     - 1.00, 0.02 to 0.2 %
   * - :class:`~vmex.core.qi.ConstructedQIResidual`
     - ``mboz=nboz=8``, ``nphi=41``, ``nalpha=12``, ``n_bounce=13``
     - ``mboz=nboz=14``, ``nphi=101``, ``nalpha=29``, ``n_bounce=31``
     - 0.98, 34 %
   * - :class:`~vmex.core.fastion.GammaC`
     - ``FastIonBudget(n_lines=8, n_transits=2)``
     - the default (16 lines, 4 transits, 24 nodes per period) or finer
     - see the convergence table below
   * - :func:`~vmex.core.neoclassical.epsilon_effective_3_2_from_state`
     - default budget (16 lines, 3 + 3 transits, 16 nodes per period, 4 pitch nodes, 32 per well)
     - 48 lines, 6 + 6 transits, 48 nodes per period, 8 pitch nodes, 64 per well
     - 0.6 % largest error over 24 surfaces (six boundaries, a QI spectrum); gradient 1.3 % in norm

The constructed-QI residual is limited by its field-line sampling, not by the
Boozer resolution (``mboz`` 6 to 24 change it by less than 0.5 %); the sampling
set above is 34 % from the converged value yet ranks equilibria at 0.98, so
report the validation set. The sampling noise of :math:`\Gamma_c` is real:
shifting the field-line origin changes the hard value by 5 to 13 % and can
reorder near-equal candidates; between distinct designs the order is stable.

**Convergence.**  Values at the default budget (64 nodes per well piece,
cut at its stationary points) with 16 / 32 / 64 lines, at :math:`s=0.5` of
four configurations (CPU).  :math:`\Gamma_c` is converged to better than
1 % at 16 lines on QH and QI, 1 % on QA and 4.5 % on the nfp 4 ellipse (still
moving at 64 lines: iota near a low-order rational costs extra lines).
:math:`\Gamma_\alpha` is converged to 0.2 % on QA and QH, 0.6 % on the nfp 4
ellipse (16 to 32 lines) and moves by 1.6 % per doubling of the lines on QI.

.. list-table::
   :header-rows: 1

   * - Case
     - :math:`\Gamma_c` at 16 / 32 / 64 lines
     - :math:`\Gamma_\alpha` at 16 / 32 / 64 lines
   * - QA
     - 0.04329 / 0.04303 / 0.04321
     - 0.1535 / 0.1538 / 0.1536
   * - QH
     - 0.01039 / 0.01037 / 0.01036
     - 0.1829 / 0.1826 / not run
   * - QI
     - 0.01510 / 0.01515 / 0.01516
     - 0.2317 / 0.2281 / 0.2243
   * - nfp 4 ellipse
     - 0.0674 / 0.0656 / 0.0643
     - 0.1697 / 0.1688 / not run

The other knobs move :math:`\Gamma_c` by less than 0.5 %: transits 2/4/8
(0.0427/0.0432/0.0434 on QA), nodes per period 12 to 96 (0.0432 to 0.0432),
pitch nodes per panel 3 to 8, and the number of panels 24 to 192.  The nodes
per well piece are the delicate knob: on QH the unsplit rule gave 0.01048, 0.01045,
0.01053, 0.01064, 0.01026 at 16, 24, 32, 48, 64 nodes (errors of 0.5-3.7 %, not
monotone, and the source of a 0.4-0.8 % drift with the number of panels); cutting wells at their stationary points
reduces the scatter to about 1 % at 48 or more nodes on QH (0.01039 +- 0.0001) and QI
(0.0151 +- 0.0001 at 48-96, one outlier of 1.5 % at 128).
:math:`\Gamma_\alpha` changes by 1.9 % from 64 to 512 nodes per piece on
``nfp4_QH_warm_start`` (:math:`s=0.5167`, 16 lines).  An equispaced :math:`\alpha`
average is spectrally accurate for a smooth integrand; the line count needed
grows as :math:`\iota` approaches a low-order rational because the lines then
sample few distinct positions.

**Which metric predicts the alpha loss.** Across the 39 optimized equilibria
the Spearman coefficient between the metric and the alpha loss is 0.93 for
:math:`\Gamma_c`, 0.64 for :math:`\epsilon_{\mathrm{eff}}^{3/2}`, 0.66 for the
mapped pwO residual and 0.05 for the constructed-QI residual. The loss follows
:math:`\Gamma_c` almost linearly, but the leave-one-out error of that map is 60
to 80 % of the spread of the losses, so :math:`\Gamma_c` ranks designs and does
not predict a fraction. Among ten QH perturbations
:math:`\epsilon_{\mathrm{eff}}^{3/2}` has no rank correlation with the loss
(0.02) and :math:`\Gamma_c` has 0.6: keep both.

**Alpha tracing.** 500 alphas for 5 ms rank the 39 equilibria like 2000 alphas
for 10 ms (Spearman 0.99); candidates whose losses differ by 1 to 2 % need the
2000-alpha run.

**Kinetic bootstrap current.** On six decks solved with the full Fokker-Planck
operator (``dkx.bootstrap.KineticBootstrapCurrent``), the
:math:`13 \times 19 \times 32 \times 5` grid is 8 % from the
:math:`15 \times 21 \times 48 \times 5` reference at the median, pure
pitch-angle scattering 74 % and the coarse pitch-angle grid 190 %, with sign
changes on the QI decks. Optimize with the cheap traced row, then compare a
Fokker-Planck solve on the finest affordable grid and refine until it stops
moving.
