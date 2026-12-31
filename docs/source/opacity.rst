Working with the opacity class
==============================

At the core of Pyharp is the way of managing and using different flavors of opacities.
We define a distinct opacity source by the file format of the data it uses to compute the
optical properties. If you have two opacity sources that share the same file format, they
belong to the same opacity source category (type).

It is also possible that user supplies a function that can compute and return the optical
properties without using any data file. See :ref:`new_opacity` for more details.

A complete list of built-in opacity types is given in the table below.

.. _opacity_choices:

.. list-table:: List of built-in opacity types
  :widths: 12 10 20
  :header-rows: 1

  * - Key
    - Format
    - Description
  * - 'jit'
    - '.pt' (saved by :func:`torch.jit.save` or :func:`pyharp.compile`)
    - Just-In-Time scripted opacity model
  * - 'molecule-line'
    - NetCDF
    - Molecular line cross sections on ``(wavenumber, pressure, del_temperature)`` with optional same-species continuum fields
  * - 'molecule-cia'
    - NetCDF
    - Collision-induced absorption binary coefficients on ``(wavenumber, pressure, del_temperature)``
  * - 'rayleigh'
    - Analytic
    - Gas Rayleigh scattering for H2, He, H2O, CH4, N2, O2, CO2, and NH3 on the active spectral grid
  * - 'water-liquid-mie'
    - Analytic + bundled table
    - Lorenz--Mie optical properties for spherical liquid-water droplets, using the Segelstein (1981) complex refractive indices by default
  * - 'water-ice-fu96-98'
    - Bundled tables
    - Water-ice cloud optical properties from Fu (1996) in the shortwave and Fu, Yang, and Sun (1998) in the infrared
  * - 'water-cloud-temperature-switch'
    - Composite
    - Temperature-partitioned liquid and ice cloud optical properties, with a linear mixed-phase transition from 253.15 to 273.15 K
  * - 'respq-table'
    - NetCDF
    - Frozen ReSPQ quadrature and component optical-property tables
  * - 'multiband-ck'
    - '.pt' (saved by :func:`torch.jit.save`)
    - Three-dimensional correlated-k opacity lookup table. The axes are:

      #. wave-mapped correlated-k axis (Gaussian quadrature points)
      #. log pressure [Pa]
      #. temperature [K]
  * - 'wavetemp'
    - '.pt' (saved by :func:`torch.jit.save`)
    - Two-dimensional continuum opacity lookup table. The axes are:

      #. wavelength [um] or wavenumber [cm^{-1}]
      #. temperature [K]
  * - 'fourcolumn'
    - Ascii
    - One-dimensional opacity lookup table. Each row is a data entry. Four columns are:

      #. wavelength [um] or wavenumber [cm^{-1}]
      #. mass extinction cross-section [m^2/kg]
      #. single scattering albedo
      #. Henyey-Greenstein asymmetry factor (g)

We give a few examples showing how to use these opacity class to load and compute optical properties.

The NetCDF dump-backed molecular opacities expect the coordinate variables
``wavenumber``, ``pressure``, ``del_temperature``, and ``temperature``.
Line opacity variables follow the naming convention ``sigma_line_<species>``.
Optional same-species continuum terms use ``sigma_continuum_<species>_*`` and
are summed into the line attenuation automatically. CIA variables use
``binary_absorption_coefficient_<species_a>_<species_b>``.
For H2O, paired ``sigma_continuum_h2o_self_mt_ckd`` and
``sigma_continuum_h2o_foreign_mt_ckd`` fields are unit-VMR components;
``MoleculeLine`` applies the runtime water and non-water mole fractions before
multiplying by the H2O molar concentration. A legacy combined MT_CKD field is
used only when the split pair is absent.

Rayleigh scattering is configured as a separate opacity source on the same
line-by-line grid. It does not need to be stored in the absorption NetCDF file:

.. code-block:: yaml

   opacities:
     rayleigh:
       type: rayleigh
       species: [H2O, CH4, CO2, H2, He]
       nmom: 4

   bands:
     - name: shortwave
       opacities: [h2o_line, ch4_line, co2_line, h2_line, rayleigh]
       solver: disort
       nstr: 4

``nmom`` should be at least 2 and normally matches ``nstr``. The opacity
returns conservative scattering and the Rayleigh Legendre moments; the
radiation band combines it with molecular absorption before calling DISORT.

A ``respq-table`` must be the only opacity source in its band. The NetCDF file
provides the spectral points, bounds, weights, pressure-temperature grid,
reference composition, and optional scattering properties. Lookup is clamped
to the table bounds and recorded in the module's ``bounds_mask`` buffer.

``molecule-line`` and ``molecule-cia`` lookups also clamp wavenumber, pressure,
and temperature anomaly to their table bounds.  Set
``warn_out_of_bounds: true`` on either opacity to report the queried and
tabulated ranges when clamping occurs.  Each affected coordinate warns only
once per opacity module, so a time-dependent calculation does not flood its
logs.  The option is false by default to preserve existing behavior and avoid
device synchronization in performance-sensitive calculations.

.. code-block:: yaml

   opacities:
     h2o-line:
       type: molecule-line
       data: [h2o_xsection.nc]
       species: [H2O]
       warn_out_of_bounds: true

.. _example_sonora:

Example 1. Compute Sonora2020 molecular opacities
-------------------------------------------------

Make sure you have downloaded the Sonora2020 database using:

.. code-block:: bash

   fetch-sonora

and preprocess the data using:

.. code-block:: python

   from pyharp.sonora import load_sonora_data, save_sonora_multiband
   fname = "sonora_2020_feh+000_co_100.data.196"

   # load sonora data into a dictionary
   data = load_sonora_data(fname)

   # save it to pt file
   save_sonora_multiband(fname, data, clean=False)

This will generate a file called
``sonora_2020_feh+000_co_100.data.196.pt`` in the current directory.

Then, we specify the fields ``type``, ``opacity_files``, and ``species_ids``
of the :class:`pyharp.opacity.OpacityOptions` class.
``species_ids`` is a list of integers that specify the index of the
dependent species in a multi-dimensional concentration array.
We will talk about the concentration array later.

.. code-block:: python

   import torch
   from pyharp.opacity import MultiBand, OpacityOptions

   # create sonora opacity
   op = OpacityOptions().type("multiband-ck")
   op.opacity_files(["sonora_2020_feh+000_co_100.data.196.pt"])
   op.species_ids([0])
   ab = MultiBand(op)

Optical properties are usually a function of temperature and pressure.
We set up an atmosphere grid of temperature and pressure values.
The opacity class will compute the optical properties for each grid point
of temperature and pressure.

.. code-block:: python

   # set up atmosphere grid
   temp = torch.tensor([100.0, 300.0, 600.0])
   pres = torch.tensor([0.1e5, 1.0e5, 10.0e5, 100.e5])
   X, Y = torch.meshgrid(temp, pres, indexing='ij')
   atm = {'temp': X, 'pres': Y}

The shape of `X` and `Y` is (3, 4), which is interpreted as having 3 columns
and 4 layers.
We use the convention that the last dimension for the temperature structure
is layers and the second to last dimension is columns.


Finally, we call the :meth:`forward <pyharp.opacity.MultiBand.forward>` method to compute the optical properties.

.. code-block:: python

   conc = torch.ones_like(atm['pres']).unsqueeze(-1)
   result = ab.forward(conc, atm)

The returned `result` is a :class:`torch.Tensor` with shape (1568, 3, 4, 1).
Pyharp is strict with the shape of the input and output tensors.
In this case, the first dimension of the result is the number of spectral grids (1568).
:mod:`pyharp.sonora` contains a database of 196 bands within each there are 8
correlated-k gaussian quadrature points. They multiply to 1568.
The second dimension is the number of columns of atmospheres (3).
The third dimension is the number of layers in each column (4).
The last dimension is the number of optical properties in the order of extinction coefficient,
single scattering albedo, and phase function moments.

The dimensions of result calculated by the ``forward`` method of an opacity class will always be (waves, columns, layers, properties).
In the example above, the last dimension is degenerate because :mod:`pyharp.sonora` only treats the molecular absorption.

The ``forward`` method of an opacity class takes two arguments:

#. ``conc``: a tensor of shape (columns, layers, species), where the last dimension is the number of species.
   When an opacity source depends on the concentrations of species,
   the ``species_ids`` field supplies the indices of the species and
   the class object retrieves their concentrations from these indices
   mapped in the last dimension. In our case, the dependent species has an index of 0.
#. ``atm``: a dictionary of tensors that provides auxiliary data to the opacity
   calculation such as temperature and pressure.
   Different opacity classes may require different auxiliary data.
   In the case of molecular absorption, the absorption cross-section depends on temperature (``temp``) and pressure (``pres``).
   Pyharp will panic and throw an error message if the required auxiliary data is not provided.

By choosing different values for the `conc` argument, the ``forward`` method can be multi-purpose:

#. if `conc` is one, the returned `result` is interpreted as the extinction coefficient in m^2/mol
#. if `conc` is concentration in mol/m^3, the returned `result` is interpreted as the extinction coefficient in 1/m.
   You can further multiply it by the layer thickness in m to get the optical thickness of the layer.

Example 2. Compute Hydrogen continuum opacities
-----------------------------------------------

Here is another demonstration of computing the hydrogen continuum opacities.
The data files have been preprocessed and are shipped when you install Pyharp.
To include them, use:

.. code-block:: python

  from pyharp import h2_cia_legacy

You can find out the absolute path of the data files using:

.. code-block:: python

  from pyharp import find_resource
  print(find_resource("H2-H2-eq.xiz.pt"))

Similar to :ref:`Example 1 <example_sonora>`, we set up the opacity class first:

.. code-block:: python

  from pyharp.opacity import OpacityOptions, WaveTemp
  op = OpacityOptions().type("wavetemp")
  op.opacity_files(["H2-H2-eq.xiz.pt", "H2-He-eq.xiz.pt"])
  op.fractions([0.9, 0.1])
  op.species_ids([0])
  ab = WaveTemp(op)

For this example, hydrogen-hydrogen continuum and hydrogen-helium continuum
are stored in two separate files. The fractions of the two molecules are 0.9 and 0.1 respectively within the species id 0.

The continuum absorption is a function of temperature and wavenumber.
Set these fields up like:

.. code-block:: python

  import numpy as np
  import torch
  atm = {
    'temp': torch.tensor([100.0, 300.0, 600.0]).unsqueeze(-1),
    'wavenumber': torch.logspace(np.log10(10), np.log10(10000), 10)
  }

Last, we call the ``forward`` method to compute the optical properties:

.. code-block:: python

  conc = torch.ones_like(atm['temp']).unsqueeze(-1)
  result = ab.forward(conc, atm)

Be aware that we have used the :meth:`torch.Tensor.unsqueeze` method to add back the degenerate dimension.

.. _new_opacity:

Example 3. Add a new opacity
----------------------------

One of the most powerful features of Pyharp is the ability to add a new opacity source easily. This is facilitated by the Just-In-Time (JIT) compilation feature of PyTorch.

JIT compilation scripts (compiles) a python module and saves the binary code to a file. The saved file can be loaded and used in the same way as the built-in opacity sources.

The class signature and variable dimensions are strict though.
The class must have a forward method that takes a concentration tensor and returns an opacity tensor.

The concentration vector is 3D with dimensions (ncol, nlyr, nspecies), where ncol is the number of columns, nlyr is the number of layers, and nspecies is the number of species.

The opacity tensor is 4D with dimensions (nwave, ncol, nlyr, nprop), where nwave is the number of wavelengths, ncol is the number of columns, nlyr is the number of layers, and nprop is the number of optical properties.

The first optical property is the total extinction cross-section [m^2/mol]. The second optical property is the single scattering albedo. Starting from the third, the optical properties are phase function moments (excluding the zero-th moment).

Let's define a grey opacity source that has 0.1 m^2/mol cross-section for all wavelengths:

.. code-block:: python

  import torch

  class GreyOpacity(torch.nn.Module):
    def __init__(self, nwave: int, nprop: int):
        super().__init__()
        self.nwave = nwave
        self.nprop = nprop

    def forward(self, conc: torch.Tensor) -> torch.Tensor:
        ncol, nlyr = conc.shape[0], conc.shape[1]
        return 0.1 * torch.ones((self.nwave, ncol, nlyr, self.nprop), dtype=torch.float64)

We provide the :func:`pyharp.compile` function that creates a model, scripts it, and saves it to a file:

.. code-block:: python

  pyharp.compile(GreyOpacity(1,1), "grey_opacity.pt")


This function is equivalent to the following three steps:

.. code-block:: python

  model = GreyOpacity(1, 1)
  scripted = torch.jit.script(model)
  scripted.save("grey_opacity.pt")

We use the :class:`pyharp.opacity.JITOpacity` class to load the JIT compiled model from the ``.pt`` file:

.. code-block:: python

  from pyharp.opacity import OpacityOptions, JITOpacity

  op = OpacityOptions().type("jit")
  op.opacity_files(["grey_opacity.pt"])

  ab = JITOpacity(op)

Finally, calculating the opacity is the same as before:

.. code-block:: python

  conc = torch.ones(3, 5)
  result = ab.forward(conc, {})


Summary
-------

From these examples, we can see that :class:`pyharp.opacity.OpacityOptions` is
the central class that manages the opacity source options.
This is a general structure of how classes in Pyharp are organized.
There is always an `Options` class that manages the parameters of a class.
The actual class that does the computation is initialized from the `Options` class.
All opacity classes within :ref:`opacity_classes` follow this pattern and :class:`pyharp.RadiationBand` and :class:`pyharp.Radiation` classes also follow this pattern.
