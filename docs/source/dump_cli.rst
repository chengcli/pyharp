pyharp-dump CLI
================

``pyharp-dump`` writes spectroscopy products as NetCDF files. It supports
single-species molecular products, CIA pair products, and gas-mixture
products built from HITRAN, HITEMP or ExoMol line data plus CIA data from
either HITRAN or the legacy Orton/Xiz H2 tables.

Basic Usage
-----------

Choose one subcommand, then choose the target with ``--species``, ``--pair``,
or ``--composition`` where supported.

.. code-block:: bash

   pyharp-dump xsection --species H2O --temperature-k 300 --pressure-bar 1 --wn-range=20,2500
   pyharp-dump xsection --pair H2-He --temperature-k 300 --pressure-bar 1 --wn-range=20,2500
   pyharp-dump xsection --pair H2-H2 --cia-model xiz --h2-state eq --temperature-k 300 --pressure-bar 1 --wn-range=20,2500
   pyharp-dump transmission --composition H2:0.9,He:0.1,H2O:0.002 --path-length-km 1 --temperature-k 300 --pressure-bar 1 --wn-range=20,2500

Without ``--output``, files are written under ``--output-dir`` using names
derived from the target, product type, pressure, temperature, and wavenumber
range. Generated names end with ``cm1`` to indicate wavenumber bounds in
``cm^-1``. For state-grid dumps, the state portion of the filename is
``<min_temp>_<max_temp>K_<min_pres>_<max_pres>bar``.

Subcommands
-----------

``xsection``
~~~~~~~~~~~~

Write absorption cross-section products.

Supported selectors:

* ``--species`` for a molecular absorber
* ``--pair`` for a CIA pair
* ``--composition`` for a gas mixture

Examples:

.. code-block:: bash

   pyharp-dump xsection --species CO2 --temperature-k 300 --pressure-bar 1 --wn-range=20,2500
   pyharp-dump xsection --pair H2-He --temperature-k 300 --pressure-bar 1 --wn-range=20,10000
   pyharp-dump xsection --pair H2-H2 --cia-model 2018 --h2-state nm --temperature-k 300 --pressure-bar 1 --wn-range=20,10000
   pyharp-dump xsection --composition H2:0.9,He:0.1,CH4:0.004,H2O:0.002 --temperature-k 300 --pressure-bar 1 --wn-range=20,2500

``transmission``
~~~~~~~~~~~~~~~~

Write transmission products over a fixed path length.

Supported selectors:

* ``--species`` for a molecular absorber
* ``--pair`` for a CIA pair
* ``--composition`` for a gas mixture

Examples:

.. code-block:: bash

   pyharp-dump transmission --species H2O --path-length-km 1 --temperature-k 300 --pressure-bar 1 --wn-range=20,2500
   pyharp-dump transmission --pair H2-He --path-length-km 1 --temperature-k 300 --pressure-bar 1 --wn-range=20,10000
   pyharp-dump transmission --pair H2-H2 --cia-model orton --h2-state eq --path-length-km 1 --temperature-k 300 --pressure-bar 1 --wn-range=20,10000
   pyharp-dump transmission --composition H2:0.9,He:0.1,H2O:0.002 --path-length-km 1 --temperature-k 300 --pressure-bar 1 --wn-range=20,2500

Shared Options
--------------

``--wn-range=min,max``
    Wavenumber bounds in ``cm^-1``. Repeat this option to write one NetCDF
    file per band. When ``--output`` is provided with multiple ranges,
    pyharp appends ``_<wnmin>_<wnmax>`` to the requested stem. Ranges are
    inclusive at both ends, so ``--wn-range=20,22`` with ``--resolution 1``
    samples ``20``, ``21``, and ``22``.

``--resolution value``
    Wavenumber spacing in ``cm^-1``. The default is ``1``.

``--temperature-k value``
    Base temperature in kelvin. The default is ``300``. Use a comma-separated
    list such as ``300,400,500`` paired one-to-one with ``--pressure-bar``.

``--pressure-bar value``
    Pressure in bar. The default is ``1``. Use a comma-separated list paired
    one-to-one with ``--temperature-k``.

``--del-temperature-k value``
    Temperature anomalies in kelvin applied to each base ``(temperature,
    pressure)`` pair. The default is ``0``. For example, ``--temperature-k
    300 --pressure-bar 1 --del-temperature-k -10,-5,0,5,10`` evaluates the
    states ``290, 295, 300, 305, 310 K`` at ``1 bar``.

``--path-length-km value``
    Transmission path length in kilometers. This option is required only for
    ``transmission`` and defaults to ``1``.

``--output path``
    Explicit NetCDF output path.

``--output-dir path``
    Directory used for auto-generated NetCDF filenames. This is ignored when
    ``--output`` is provided.

``--hitran-dir path``
    Directory used for cached HITRAN line and CIA files. The default is
    ``hitran``.

``--hitemp-dir path``
    Directory of HITEMP files that you downloaded. See `Line Sources`_.

``--exomol-dir path``
    Directory of ExoMol files. Missing files are downloaded into it. See
    `Line Sources`_.

``--line-source SPECIES:SOURCE,...``
    Line source per species: ``hitran``, ``hitemp`` or ``exomol``, for example
    ``H2O:exomol,CH4:hitemp``.

``--line-engine {hapi,fast,cpp}``
    Calculator for HITRAN and HITEMP lines. ``hapi`` is the default. ``fast``
    (numpy) and ``cpp`` (compiled) use the same line model and run faster;
    ``cpp`` is the fastest. ExoMol lines use ``--exomol-engine``.

``--exomol-engine {pyexocross,cpp}``
    Calculator for ExoMol lines. ``pyexocross`` is the default and is installed
    separately. See `ExoMol`_.

``--cia-dir path``
    Directory used for alternate CIA tables when ``--cia-model`` is ``xiz``
    or ``orton``. The default is ``orton_xiz_cia``.

``--cia-model value``
    CIA model selector for ``--pair`` workflows. ``auto``, ``2011``, and
    ``2018`` use HITRAN. ``xiz`` and ``orton`` use the legacy H2 tables.

``--h2-state {eq,nm}``
    H2 spin-state selector for ``--pair`` workflows. This affects the
    HITRAN ``2018`` H2-H2 and ``2011`` H2-CH4 tables and the legacy
    ``xiz``/``orton`` tables. ``--cia-model 2011`` ignores it for H2-H2 and
    H2-He.

``--refresh-hitran`` and ``--refresh-cia``
    Re-download cached HITRAN line or CIA inputs.

``--broadening-composition BROADENER:FRACTION,...``
    Broadening gas composition for molecular line calculations. This affects
    line absorption only, not CIA-only ``--pair`` workflows.

Target Selection
----------------

Use ``--species`` for any molecule of HITRAN or ExoMol, such as ``H2O``,
``CO2``, ``CH4``, ``HCN`` or ``TiO``. Ions are written with their charge, such
as ``H3+``. Molecules that HITRAN lacks use ExoMol lines. Variable names in the
output write ``+`` as ``_p``, for example ``sigma_line_h3_p``.

Use ``--pair`` for CIA pairs such as ``H2-H2`` and ``H2-He``.

For pair workflows, ``--cia-model`` determines both the backend and the file
family:

* ``--cia-model auto`` uses the built-in HITRAN default filename mapping
* ``--cia-model 2011`` resolves ``H2-H2_2011.cia`` or ``H2-He_2011.cia``, and for H2-CH4 ``H2-CH4_eq_2011.cia`` or ``H2-CH4_norm_2011.cia`` by ``--h2-state eq|nm``
* ``--cia-model 2018 --h2-state eq|nm`` resolves ``H2-H2_eq_2018.cia`` or ``H2-H2_norm_2018.cia``
* ``--cia-model xiz|orton --h2-state eq|nm`` resolves one of the downloaded legacy H2 tables

If a requested HITRAN pair/model/state combination has no configured file,
pyharp raises an error instead of silently falling back to another CIA file.

Use ``--composition`` for gas mixtures:

.. code-block:: bash

   --composition H2:0.9,He:0.1,CH4:0.004,H2O:0.002,NH3:0.0003

Line Sources
------------

.. list-table::
   :header-rows: 1
   :widths: 14 36 50

   * - Source
     - Molecules
     - Files
   * - HITRAN
     - 61
     - Downloaded automatically into ``--hitran-dir``. The default source.
   * - HITEMP
     - H2O, CO2, N2O, CO, CH4, NO, NO2, OH
     - Download them yourself; pass ``--hitemp-dir``.
   * - ExoMol
     - 103, such as TiO, VO, FeH, SiO and H3+
     - Downloaded automatically into ``--exomol-dir``.

The source of each species is chosen as follows:

#. The ``--line-source`` entry of the species, if there is one.
#. HITEMP or ExoMol, if ``--hitemp-dir`` or ``--exomol-dir`` has files for it.
   If both do, pyharp stops and asks for ``--line-source``.
#. ExoMol, if HITRAN lacks the molecule, or if it is the only species requested
   and ``--exomol-dir`` is given.
#. HITRAN otherwise.

HITEMP
~~~~~~

HITEMP files need a free HITRAN login, so pyharp does not download them. Get
them from https://hitran.org/hitemp/ and keep their names, such as
``02_HITEMP2024.par.bz2`` or ``01_00000-00050_HITEMP2010.zip``. Files may stay
compressed and may be in subdirectories.

.. code-block:: bash

   pyharp-dump xsection --species CO2 --hitemp-dir hitemp --line-engine cpp \
       --temperature-k 1000 --pressure-bar 1 --wn-range=2000,2500

If files are missing, pyharp names the file to download. A species without
files uses HITRAN lines and a message says so. H2O comes in 34 files by
wavenumber; if one that the range needs is missing, pyharp stops. Filtered
tables are cached under ``--hitran-dir`` in ``hitemp`` and can take tens of GB.

ExoMol
~~~~~~

ExoMol lines are computed by `PyExoCross <https://github.com/ExoMol/PyExoCross>`_, a
package of the ExoMol group. It is not installed with pyharp, so install it first:

.. code-block:: bash

   pip install "pyharp[exomol]"

or, if pyharp is already installed, ``pip install pyexocross beautifulsoup4``. It needs
Python 3.12 or older and has a GPL-3.0 license. HITRAN and HITEMP lines do not need it.
pyharp runs PyExoCross on the CPU. For transition files above about 50 MB in total,
PyExoCross writes a cache into a temporary folder. It is made in ``--hitran-dir`` and
removed at the end.
Then ask for ExoMol lines:

.. code-block:: bash

   pyharp-dump xsection --species CO --exomol-dir exomol --temperature-k 1000 --pressure-bar 1 --wn-range=1900,2400
   pyharp-dump xsection --species H2O --exomol-dir exomol --temperature-k 1000 --pressure-bar 1 --wn-range=1000,1100
   pyharp-dump xsection --composition H2:0.9,He:0.09,H2O:0.01 --exomol-dir exomol --line-source H2O:exomol \
       --temperature-k 1000 --pressure-bar 1 --wn-range=1000,1100

pyharp downloads the line list that ExoMol recommends, for isotopologues above
5% natural abundance, and only the wavenumbers the run needs. Later runs add the
files they lack, and interrupted downloads resume. Without ``--exomol-dir`` the
files go to ``exomol_lists`` under ``--hitran-dir``. Each species gets a
subdirectory.

Downloads above 1 GB ask for confirmation. Some lists are very large: H2O
POKAZATEL is about 50 GB in all. Batch jobs cannot answer the question, so
download large lists first by running the command in a terminal, or answer it
in the script with ``echo y | pyharp-dump ...``.

You can also put files into the directory yourself, with their original names:
``.states``, ``.trans``, ``.pf``, ``.def``, ``.def.json`` and ``.broad``. Then only the
isotopologues present are included. Both the ``.def`` and the ``.def.json`` file are needed:
the default widths come from the first, and PyExoCross reads the second, which pyharp
downloads if it is missing. Temperatures must lie within the ``.pf`` file.

All lines are summed and no line table is written. The ``pyharp-plot
overview`` does write a table under ``--hitran-dir``, because it marks single
lines; it prints the expected size first.

With ``--exomol-engine cpp``, pyharp warns if the ``.pf`` partition function differs by more than 5% from the
sum over the ``.states`` file. Line strengths scale with its inverse, so check
the data on the ExoMol page of the molecule. LiH+ cannot be used yet, because
ExoMol has no ``.pf`` file for it.

Lines are cut at 25 cm\ :sup:`-1` from their center. H2O files from ExoMol contain no
MT_CKD continuum, because PyExoCross cannot subtract the value of each line at the
cutoff, as that continuum requires. Absorption between the lines may then be too weak.
The NetCDF attributes ``exomol_line_engine`` and ``h2o_continuum`` record this.

``--exomol-engine cpp`` uses pyharp's own compiled kernel instead of PyExoCross. It needs
no extra package, adds the MT_CKD continuum to H2O, and reads the transition files once
for all ranges, temperatures and pressures.

Broadening Behavior
-------------------

If ``--broadening-composition`` is omitted for single-species molecular
products, pyharp defaults to ``self`` broadening. For mixture workflows,
pyharp defaults to the mixture composition itself as the requested line
broadening composition.

If a requested foreign broadener is not available in the line data of the
active absorber, pyharp falls back to ``air`` for that fraction and prints the
effective broadening summary.

Many ExoMol molecules have no measured air or self widths. pyharp then uses the
default of the ``.def`` file. If that is empty too, air and self widths stand in
for each other, and with neither it uses 0.07 cm\ :sup:`-1`/atm with a
temperature exponent of 0.5. The printed summary says which was used. Check it
at high pressure, where line widths matter most. PyExoCross also uses 0.07 and 0.5,
without notice, for lines that a ``.broad`` file does not cover. Examples are lines beyond
the last m of the file, which matter at high temperature, and lines whose J changes by more
than 1 when the file lists widths by m. For HF, for example, the
default is 0.07 cm\ :sup:`-1`/atm while HITRAN gives self widths of 0.60 to
0.73. Prefer HITRAN lines for H2 at temperatures they cover: its ExoMol files
have no self widths, and the air widths used instead (0.043 to 0.067) are far
above the HITRAN self width of 0.0025.

For molecules such as H2O, H2S and NH3, some ExoMol files list widths by J and
K. With ``--exomol-engine cpp``, pyharp uses their mean over K for each J.

H2O MT_CKD continuum components
-------------------------------

For H2O ``xsection`` products, ``pyharp-dump`` stores the MT_CKD self and
foreign continua as two separate fields:

* ``sigma_continuum_h2o_self_mt_ckd``
* ``sigma_continuum_h2o_foreign_mt_ckd``

Both fields have units of ``cm^2 molecule^-1`` and contain the corresponding
unit-VMR MT_CKD component. They are not multiplied by the H2O mole fraction in
the NetCDF file. No additional CLI option is required: the split fields are
written automatically for both ``--species H2O`` and any ``--composition``
that contains H2O. The exception is H2O with ExoMol lines, which has these fields
only with ``--exomol-engine cpp`` (see `ExoMol`_).

Keeping the two fields separate allows one opacity table to be reused for
different atmospheric compositions. At run time, ``MoleculeLine`` calculates
the local H2O volume mixing ratio from the concentration tensor and forms

.. math::

   \sigma_{\mathrm{cont}} =
   x_{\mathrm{H_2O}}\,\sigma_{\mathrm{self}} +
   \left(1-x_{\mathrm{H_2O}}\right)\sigma_{\mathrm{foreign}}.

The continuum attenuation is then the composition-weighted continuum cross
section multiplied by the H2O number density. In other words, ``self`` and
``foreign`` describe the collision partner of an absorbing H2O molecule; they
are not two additional atmospheric species.

The ``--broadening-composition`` option controls line broadening only.
It does not pre-weight these continuum fields. For a single-species
``--species H2O`` calculation, the diagnostic ``sigma_total`` corresponds to
pure H2O. For ``--composition``, ``sigma_total`` is evaluated using the
requested mixture, while the two component fields remain unweighted so they
can be used later with a different composition.

New ``MoleculeLine`` readers require both split fields when either one is
present. They also remain compatible with an older table containing only
``sigma_continuum_h2o_mt_ckd``; that legacy combined field is used directly
and cannot be reweighted for a different H2O abundance. Conversely, an older
reader that only recognizes the combined field cannot use a newly generated
split-continuum table.

Multi-band Output
-----------------

Repeat ``--wn-range`` to compute multiple bands in one run:

.. code-block:: bash

   pyharp-dump xsection --species H2O --temperature-k 300 --pressure-bar 1 \
       --wn-range=20,2500 --wn-range=2500,10000

This writes one file for ``[20, 2500]`` and one file for ``[2500, 10000]``.
Adjacent repeated ranges duplicate the shared boundary sample. If
``--output output/h2o.nc`` is provided, the generated files are
``output/h2o_20_2500.nc`` and ``output/h2o_2500_10000.nc``.

Auto-generated filenames follow the pattern
``<target>_<product>_<min_temp>_<max_temp>K_<min_pres>_<max_pres>bar_<wnmin>_<wnmax>cm1``.

State Grid Output
-----------------

Dump products are always written on the dimensions
``(del_temperature, pressure, wavenumber)``. The ``pressure`` coordinate
stores the paired ``--pressure-bar`` values converted to ``Pa``,
``del_temperature`` stores the requested anomalies, and the ``temperature``
data variable has dimensions ``(pressure,)`` with the base temperatures from
``--temperature-k``.

Even a single ``(temperature, pressure)`` pair is written with degenerate
``del_temperature`` and ``pressure`` dimensions of length one.

Parallel execution is flattened across all requested
``wn_range × pressure × del_temperature`` jobs.

NetCDF Naming Conventions
-------------------------

The dump CLI uses semantic field names and stores physical units in variable
attributes rather than in variable names.

Xsection outputs
~~~~~~~~~~~~~~~~

Single-species xsection dumps use names such as:

* ``sigma_line_h2o``
* ``sigma_continuum_h2o_self_mt_ckd``
* ``sigma_continuum_h2o_foreign_mt_ckd``
* ``sigma_cia_h2o_h2o``
* ``binary_absorption_coefficient_h2o_h2o``
* ``sigma_total``

The two split MT_CKD fields contain unit-VMR self and foreign components.
``MoleculeLine`` weights them at runtime by ``xH2O`` and ``1 - xH2O`` as
described in `H2O MT_CKD continuum components`_.

Pair xsection dumps use:

* ``binary_absorption_coefficient``

Composition xsection dumps contain one file with multiple component fields:

* ``sigma_line_<species>`` for unweighted line cross sections
* ``sigma_continuum_h2o_self_mt_ckd`` and
  ``sigma_continuum_h2o_foreign_mt_ckd`` for unit-VMR H2O continuum
  components, weighted by ``MoleculeLine`` at runtime
* ``binary_absorption_coefficient_<pair>`` for unweighted CIA binary coefficients
* ``sigma_total`` for the composition-weighted total cross section

For composition xsection dumps, component fields are not weighted by mole
fraction. Only ``sigma_total`` represents the weighted mixture result.

Transmission outputs
~~~~~~~~~~~~~~~~~~~~

Transmission dumps follow the same component naming pattern and add weighted
attenuation coefficients in ``m^-1``.

Examples:

* ``transmittance_line_h2o``
* ``attenuation_line_h2o``
* ``transmittance_continuum_h2o_mt_ckd``
* ``attenuation_continuum_h2o_mt_ckd``
* ``transmittance_cia_h2_he``
* ``attenuation_cia_h2_he``
* ``transmittance_total``
* ``attenuation_total``

Unlike ``xsection`` output, a ``transmission`` product has already been
evaluated for the selected species or composition and path length. Its H2O
continuum variables therefore contain the combined, composition-weighted
self-plus-foreign continuum and retain the unsplit
``*_continuum_h2o_mt_ckd`` names. They are diagnostic transmission products,
not reusable ``MoleculeLine`` opacity-table inputs.

Global Attributes
-----------------

Species and pair dumps include ``species_name`` plus the thermodynamic state.

Composition dumps include both:

* ``composition_input`` with the original input string
* ``species_name`` as a plain comma-separated species list such as
  ``H2,He,CH4,H2O,NH3``

Examples
--------

Single-species xsection with custom broadening:

.. code-block:: bash

   pyharp-dump xsection \
       --species H2O \
       --temperature-k 300 \
       --pressure-bar 1 \
       --broadening-composition H2:0.9,He:0.1 \
       --wn-range=20,2500

Multi-band xsection in one run:

.. code-block:: bash

   pyharp-dump xsection \
       --species H2O \
       --temperature-k 300 \
       --pressure-bar 1 \
       --wn-range=20,2500 \
       --wn-range=2500,10000

Paired state grid with temperature anomalies:

.. code-block:: bash

   pyharp-dump xsection \
       --species H2O \
       --temperature-k 300,400 \
       --pressure-bar 1,10 \
       --del-temperature-k -10,-5,0,5,10 \
       --wn-range=20,2500

Composition transmission dump:

.. code-block:: bash

   pyharp-dump transmission \
       --composition H2:0.9,He:0.1,CH4:0.004,H2O:0.002 \
       --path-length-km 1 \
       --temperature-k 300 \
       --pressure-bar 1 \
       --wn-range=20,2500
