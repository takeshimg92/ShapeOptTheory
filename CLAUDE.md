We want to implement toy examples and nice visualizations to make the discussion in NOTES.md concrete. 

Namely, we want to use some simple meshes (like a hemisphere) and differentiable objectives / constraints (can be structural or thermal) in 3D solids and shells to compare shape derivatives under DTO and OTD approaches. We also want to show how regularization and smoothing change the gradients.

Ideally, less is more in terms of amount of code and amount of text. Being succinct and straightforward is a must. Planning before coding too. 

The project is uv-managed - use uv add, uv lock etc to manage the project and dependencies. Let us use standard support libraries (numpy, matplotlib, pyvista, vtk) and also AD libraries like JAX or pytorch; for off-the-shelf FEM and shape opt, be mindful that some need a lot of additional building/installing (like fenics and firedrake if we are not using conda). In the worst case scenario we don't use any of these libraries and just implement the basic solvers from scratch.

