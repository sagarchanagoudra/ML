import pyvista as pv

print("Initializing 3D viewport...")

plotter = pv.Plotter()

plotter.add_mesh(
    pv.Sphere(),
    color="orange",
    show_edges=True
)

plotter.add_axes()
plotter.show_grid()

print("3D viewport running!")

plotter.show()