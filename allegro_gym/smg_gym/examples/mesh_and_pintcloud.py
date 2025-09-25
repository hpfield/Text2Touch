import trimesh
import plotly.graph_objects as go

# Load the .obj mesh file
mesh = trimesh.load_mesh("/home/qt21590/Documents/Projects/isaac_gym/smg_gym/smg_gym/assets/robot_assets/allegro_hora/digitac/standard_digitac/digitac_asmb_hollow/meshes/digit_body1.obj")
# Get vertices and faces from the mesh
vertices = mesh.vertices
faces = mesh.faces

# Create a Plotly mesh3d object
mesh3d = go.Mesh3d(
    x=vertices[:, 0],
    y=vertices[:, 1],
    z=vertices[:, 2],
    i=faces[:, 0],
    j=faces[:, 1],
    k=faces[:, 2],
    opacity=0.5,
    colorscale='Viridis',
)

# Create a layout for the plot
layout = go.Layout(
    scene=dict(aspectmode="data"),
)

# Create a Plotly figure and add the mesh3d object
fig = go.Figure(data=[mesh3d], layout=layout)

# Show the interactive plot
fig.show()
