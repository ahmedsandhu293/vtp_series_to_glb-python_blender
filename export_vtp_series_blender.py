import sys, os, json, vtk, bpy
from mathutils import Vector
import time
import gc
import psutil

# CLI args
argv = sys.argv[sys.argv.index("--") + 1:] if "--" in sys.argv else []
if len(argv) < 3:
    raise SystemExit("Usage: blender --background --python export_vtp_series_blender.py -- <series_file> <output_glb> <fps>")
series_file, output_glb, fps = argv[0], argv[1], int(argv[2])
if fps <= 0:
    raise ValueError("FPS must be positive")

print(f"SERIES_FILE: {series_file}, OUTPUT_GLB: {output_glb}, FPS: {fps}")

# Limit frames to avoid memory error during export
MAX_FRAMES = 10  # Change this number as needed to avoid memory issues
print(f"Limiting processing to first {MAX_FRAMES} frames to reduce memory usage.")

# Read VTP points and faces
def read_vtp_points_faces(vtp_path):
    start_time = time.time()
    reader = vtk.vtkXMLPolyDataReader()
    reader.SetFileName(vtp_path)
    reader.Update()
    polydata = reader.GetOutput()
    if polydata.GetNumberOfPoints() == 0:
        raise ValueError(f"No points in {vtp_path}")
    
    points_array = polydata.GetPoints().GetData()
    points = [points_array.GetTuple(i) for i in range(polydata.GetNumberOfPoints())]
    faces = []
    for i in range(polydata.GetNumberOfCells()):
        if polydata.GetCellType(i) != vtk.VTK_POLYGON:
            continue
        cell = polydata.GetCell(i)
        ids = [cell.GetPointId(j) for j in range(cell.GetNumberOfPoints())]
        if len(ids) == 3:
            faces.append(tuple(ids))
        elif len(ids) > 3:
            for k in range(1, len(ids) - 1):
                faces.append((ids[0], ids[k], ids[k + 1]))
    print(f"Read VTP {vtp_path} in {time.time() - start_time:.2f} seconds, "
          f"{len(points)} points, {len(faces)} faces")
    return points, faces, reader, polydata

# Load series
if not os.path.exists(series_file):
    raise FileNotFoundError(series_file)
with open(series_file) as f:
    meta = json.load(f)
files = [entry["name"] for entry in meta.get("files", [])]
if not files:
    raise ValueError("No files in series.")
base_dir = os.path.dirname(os.path.abspath(series_file))
vtp_paths = [os.path.join(base_dir, p) for p in files]
for vtp_path in vtp_paths:
    if not os.path.exists(vtp_path):
        raise FileNotFoundError(f"VTP file not found: {vtp_path}")

# Clear scene
bpy.ops.object.select_all(action='SELECT')
bpy.ops.object.delete()
scene = bpy.context.scene
scene.render.fps = fps
scene.frame_start = 1
collection = scene.collection

# Create sphere mesh for instancing
bpy.ops.mesh.primitive_uv_sphere_add(radius=0.02)
sphere_mesh = bpy.context.active_object.data
bpy.ops.object.delete()

# Process frames - only up to MAX_FRAMES
objects = []
total_start_time = time.time()
for frame_num, vtp_path in enumerate(vtp_paths[:MAX_FRAMES], start=1):
    frame_start_time = time.time()
    print(f"Importing frame {frame_num}/{min(len(vtp_paths), MAX_FRAMES)}: {vtp_path}")
    try:
        verts, faces, reader, polydata = read_vtp_points_faces(vtp_path)
    except Exception as e:
        print(f"Error processing {vtp_path}: {e}, skipping")
        continue

    # Log memory usage
    process = psutil.Process()
    mem_info = process.memory_info()
    print(f"Memory usage before processing: {mem_info.rss / 1024**2:.2f} MB")

    # Create object with mesh data
    mesh = bpy.data.meshes.new(f"frame_{frame_num}_mesh")
    obj = bpy.data.objects.new(f"frame_{frame_num}", mesh)
    collection.objects.link(obj)

    if faces:
        mesh.from_pydata(verts, [], faces)
        mesh.update()
    else:
        # Use geometry nodes for point cloud instancing
        mesh.from_pydata(verts, [], [])
        modifier = obj.modifiers.new(name="GeometryNodes", type='NODES')
        node_group = bpy.data.node_groups.new(name=f"Instancing_{frame_num}", type='GeometryNodeTree')
        modifier.node_group = node_group
        nodes = node_group.nodes
        input_node = nodes.new('NodeGroupInput')
        output_node = nodes.new('NodeGroupOutput')
        node_group.interface.new_socket(name="Geometry", in_out='INPUT', socket_type='NodeSocketGeometry')
        node_group.interface.new_socket(name="Geometry", in_out='OUTPUT', socket_type='NodeSocketGeometry')
        instance_node = nodes.new('GeometryNodeInstanceOnPoints')
        sphere_node = nodes.new('GeometryNodeMeshUVSphere')
        realize_node = nodes.new('GeometryNodeRealizeInstances')
        sphere_node.inputs['Radius'].default_value = 0.02
        sphere_node.inputs['Segments'].default_value = 8
        sphere_node.inputs['Rings'].default_value = 4
        node_group.links.new(input_node.outputs[0], instance_node.inputs['Points'])
        node_group.links.new(sphere_node.outputs['Mesh'], instance_node.inputs['Instance'])
        node_group.links.new(instance_node.outputs['Instances'], realize_node.inputs['Geometry'])
        node_group.links.new(realize_node.outputs['Geometry'], output_node.inputs[0])
        if len(verts) < 50000:
            bpy.context.view_layer.objects.active = obj
            try:
                bpy.ops.object.modifier_apply(modifier="GeometryNodes")
            except Exception as e:
                print(f"Warning: Failed to apply modifier for frame {frame_num}: {e}, exporting with modifier")
        else:
            print(f"Warning: Skipping modifier apply for {len(verts)} points to avoid memory crash")

    # Clear existing animation data
    if obj.animation_data:
        obj.animation_data_clear()

    # Animate visibility with constant interpolation
    for f in range(1, min(len(vtp_paths), MAX_FRAMES) + 2):
        obj.hide_render = obj.hide_viewport = (f != frame_num)
        obj.keyframe_insert("hide_render", frame=f)
        obj.keyframe_insert("hide_viewport", frame=f)
        # Set constant interpolation for keyframes
        if obj.animation_data and obj.animation_data.action:
            for fcurve in obj.animation_data.action.fcurves:
                for kf in fcurve.keyframe_points:
                    if kf.co[0] == f:
                        kf.interpolation = 'CONSTANT'
        print(f"Frame {frame_num}: Set visibility {'visible' if f == frame_num else 'hidden'} at frame {f}")

    objects.append(obj)
    polydata = None
    reader = None
    gc.collect()
    elapsed = time.time() - frame_start_time
    print(f"Frame {frame_num} processed in {elapsed:.2f} seconds")
    print(f"Memory usage after processing: {process.memory_info().rss / 1024**2:.2f} MB")
    remaining_frames = min(len(vtp_paths), MAX_FRAMES) - frame_num
    if elapsed > 0:
        eta = remaining_frames * elapsed
        print(f"Estimated time remaining: {eta / 60:.2f} minutes")

scene.frame_end = min(len(vtp_paths), MAX_FRAMES) + 1

# Export GLB
print(f"Exporting GLB: {output_glb}")
export_start_time = time.time()
bpy.ops.export_scene.gltf(filepath=os.path.abspath(output_glb),
                          export_format='GLB',
                          export_animations=True,
                          export_apply=True,
                          export_materials='NONE',
                          export_optimize_animation_size=False)
print(f"Export completed in {time.time() - export_start_time:.2f} seconds")

# Cleanup
for obj in objects:
    bpy.data.objects.remove(obj, do_unlink=True)
for mesh in bpy.data.meshes:
    bpy.data.meshes.remove(mesh)
for node_group in bpy.data.node_groups:
    bpy.data.node_groups.remove(node_group)
print(f"Total processing time: {(time.time() - total_start_time) / 60:.2f} minutes")
