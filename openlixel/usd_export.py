"""OpenUSD scene export (usd-core): the lidar map as UsdGeomPoints, the mesh as UsdGeomMesh and
the Gaussian splat as UsdVolParticleField3DGaussianSplat (OpenUSD's native splat schema).
Opens in Omniverse / Isaac Sim, usdview, Houdini, Blender 4+ (points/mesh) and other
USD tools. The stage is Z-up, in metres; geometry is stored relative to /World's translation
so float32 precision is kept for georeferenced coordinates."""
import numpy as np

from .util import log


def srgb_to_linear(c):
    c = np.asarray(c, np.float32)
    return np.where(c <= 0.04045, c / 12.92, ((c + 0.055) / 1.055) ** 2.4).astype(np.float32)


def write_usd(path, origin, points=None, mesh=None, splat=None, point_width=0.01, meta=None):
    """origin: (3,) float64 placed as /World translate; all inputs are in the same frame as
    origin (they are re-expressed relative to it).
    points: dict xyz (N,3), rgb (N,3) uint8 optional.
    mesh: dict vertices (V,3), faces (F,3), colors (V,3|4) uint8 optional.
    splat: dict from splat_io.read_ply."""
    from pxr import Gf, Sdf, Usd, UsdGeom, UsdVol, Vt
    origin = np.asarray(origin, np.float64)
    st = Usd.Stage.CreateNew(path)
    UsdGeom.SetStageUpAxis(st, UsdGeom.Tokens.z)
    UsdGeom.SetStageMetersPerUnit(st, 1.0)
    world = UsdGeom.Xform.Define(st, "/World")
    world.AddTranslateOp(UsdGeom.XformOp.PrecisionDouble).Set(Gf.Vec3d(*origin.tolist()))
    st.SetDefaultPrim(world.GetPrim())
    if meta:
        world.GetPrim().SetCustomData({k: str(v) for k, v in meta.items()})

    def rel(x):
        return np.ascontiguousarray(np.asarray(x, np.float64) - origin, np.float32)

    def extent(x):
        return Vt.Vec3fArray.FromNumpy(np.stack([x.min(0), x.max(0)]).astype(np.float32))

    if points is not None:
        P = rel(points["xyz"])
        g = UsdGeom.Points.Define(st, "/World/Map")
        g.CreatePointsAttr(Vt.Vec3fArray.FromNumpy(P))
        g.CreateWidthsAttr(Vt.FloatArray([point_width]))
        g.SetWidthsInterpolation(UsdGeom.Tokens.constant)
        g.CreateExtentAttr(extent(P))
        if points.get("rgb") is not None:
            pv = g.CreateDisplayColorPrimvar(UsdGeom.Tokens.vertex)
            pv.Set(Vt.Vec3fArray.FromNumpy(srgb_to_linear(points["rgb"][:, :3] / 255.0)))
        log(f"  USD: {len(P):,} map points")
    if mesh is not None:
        V = rel(mesh["vertices"])
        F = np.asarray(mesh["faces"], np.int32)
        m = UsdGeom.Mesh.Define(st, "/World/Mesh")
        m.CreatePointsAttr(Vt.Vec3fArray.FromNumpy(V))
        m.CreateFaceVertexCountsAttr(Vt.IntArray.FromNumpy(np.full(len(F), 3, np.int32)))
        m.CreateFaceVertexIndicesAttr(Vt.IntArray.FromNumpy(F.reshape(-1)))
        m.CreateSubdivisionSchemeAttr(UsdGeom.Tokens.none)
        m.CreateExtentAttr(extent(V))
        m.CreateDoubleSidedAttr(True)
        if mesh.get("colors") is not None:
            pv = m.CreateDisplayColorPrimvar(UsdGeom.Tokens.vertex)
            pv.Set(Vt.Vec3fArray.FromNumpy(srgb_to_linear(np.asarray(mesh["colors"])[:, :3] / 255.0)))
        log(f"  USD: mesh with {len(V):,} vertices, {len(F):,} triangles")
    if splat is not None:
        P = rel(splat["xyz"])
        n = len(P)
        s = UsdVol.ParticleField3DGaussianSplat.Define(st, "/World/Splat")
        s.CreatePositionsAttr(Vt.Vec3fArray.FromNumpy(P))
        q = splat["rot"]                                                       # w, x, y, z
        # GfQuatf memory layout is (x, y, z, real)
        s.CreateOrientationsAttr(Vt.QuatfArray.FromNumpy(np.ascontiguousarray(q[:, [1, 2, 3, 0]], np.float32)))
        s.CreateScalesAttr(Vt.Vec3fArray.FromNumpy(np.exp(splat["scale"]).astype(np.float32)))
        s.CreateOpacitiesAttr(Vt.FloatArray.FromNumpy((1.0 / (1.0 + np.exp(-splat["opacity"]))).astype(np.float32)))
        deg = {0: 0, 3: 1, 8: 2, 15: 3}[splat["f_rest"].shape[1]]
        sh = np.concatenate([splat["f_dc"][:, None, :], splat["f_rest"]], 1)   # (N, (deg+1)^2, 3)
        api = UsdVol.ParticleFieldSphericalHarmonicsAttributeAPI(s.GetPrim())
        api.CreateRadianceSphericalHarmonicsDegreeAttr(deg)
        api.CreateRadianceSphericalHarmonicsCoefficientsAttr(
            Vt.Vec3fArray.FromNumpy(np.ascontiguousarray(sh.reshape(-1, 3), np.float32)))
        s.CreateExtentAttr(extent(P))
        log(f"  USD: splat with {n:,} Gaussians (degree {deg} SH)")
    st.GetRootLayer().Save()
    return path
