#include <limits>

#include <ir/ir_serialize.h>

#include "d3d11_device.h"
#include "d3d11_shader.h"
#include "d3d11_tir.h"

namespace dxvk {

  namespace ir = dxbc_spv::ir;

  namespace {

    /** D3D's standard sample patterns, in 1/16 pixel from the pixel center */
    struct D3D11TirSample {
      int32_t x;
      int32_t y;
    };

    const std::array<D3D11TirSample, 2u>  g_pattern2  = {{ { 4,  4 }, {-4, -4 } }};
    const std::array<D3D11TirSample, 4u>  g_pattern4  = {{ {-2, -6 }, { 6, -2 }, {-6,  2 }, { 2,  6 } }};
    const std::array<D3D11TirSample, 8u>  g_pattern8  = {{ { 1, -3 }, {-1,  3 }, { 5,  1 }, {-3, -5 },
                                                           {-5,  5 }, {-7, -1 }, { 3,  7 }, { 7, -7 } }};
    const std::array<D3D11TirSample, 16u> g_pattern16 = {{ { 1,  1 }, {-1, -3 }, {-3,  2 }, { 4, -1 },
                                                           {-5, -2 }, { 2,  5 }, { 5,  3 }, { 3, -5 },
                                                           {-2,  6 }, { 0, -7 }, {-4, -6 }, {-6,  4 },
                                                           {-8,  0 }, { 7, -4 }, { 6,  7 }, {-7, -8 } }};

    std::pair<const D3D11TirSample*, uint32_t> GetSamplePattern(UINT SampleCount) {
      switch (SampleCount) {
        case  2u: return { g_pattern2.data(),  2u };
        case  4u: return { g_pattern4.data(),  4u };
        case  8u: return { g_pattern8.data(),  8u };
        case 16u: return { g_pattern16.data(), 16u };
        default:  return { nullptr, 0u };
      }
    }

    /** Fixed-point subpixel precision, 16.8 as D3D specifies */
    constexpr uint32_t SubpixelBits = 8u;
    constexpr float    SubpixelScale = float(1u << SubpixelBits);

    /** The guard band, in pixels each way from the origin: past every
     *  viewport D3D allows, and close enough that a vertex inside keeps its
     *  subpixels through the viewport transform's float math. A triangle
     *  with a vertex outside it or behind the eye is clipped to it. */
    constexpr float    GuardBand = float(1u << 16u);

    /** Bound of a vertex coordinate in the guard band, in subpixels */
    constexpr float    MaxFixedCoord = GuardBand * SubpixelScale;

    constexpr uint32_t FlagValid = 0x1u;
    constexpr uint32_t FlagTopLeftShift = 1u;

    /** Least margin, in subpixels, by which a dilated triangle's outline
     *  clears every pixel center with a sample of the pattern inside the
     *  triangle, however the rasterizer snaps the emitted vertices */
    constexpr uint32_t DilationMargin = 4u;

    /** The nine points of a dilated triangle's outline as a strip,
     *  zigzagging from both of its ends towards the middle */
    constexpr std::array<uint32_t, 9u> DilatedStrip = {{ 0u, 1u, 8u, 2u, 7u, 3u, 6u, 4u, 5u }};

    /** Smallest 1 / w, relative to its terms, of a point
     *  still on the triangle's side of the plane's horizon */
    constexpr float    HorizonMargin = 1.0f / float(1u << 20u);

    /** Most points of a clipped triangle's outline: the
     *  viewport's rectangle cut by each of the three edges */
    constexpr uint32_t ClippedOutlinePoints = 7u;


    /**
     * \brief Typed helpers over an IR builder
     *
     * Keeps the arithmetic of the coverage computation readable.
     * Float operations are precise so that every driver computes
     * the same coverage, as a D3D rasterizer would.
     */
    class D3D11TirIr {

    public:

      explicit D3D11TirIr(ir::Builder& builder)
      : m_b(builder) { }

      ir::Builder& b() { return m_b; }

      ir::SsaDef u32(uint32_t v) { return m_b.makeConstant(v); }
      ir::SsaDef i32(int32_t v)  { return m_b.makeConstant(v); }
      ir::SsaDef i64(int64_t v)  { return m_b.makeConstant(v); }
      ir::SsaDef f32(float v)    { return m_b.makeConstant(v); }
      ir::SsaDef bconst(bool v)  { return m_b.makeConstant(v); }

      ir::SsaDef addr(uint32_t a) { return u32(a); }
      ir::SsaDef addr(uint32_t a, uint32_t b) { return m_b.makeConstant(a, b); }
      ir::SsaDef addr(uint32_t a, uint32_t b, uint32_t c) { return m_b.makeConstant(a, b, c); }

      ir::SsaDef fadd(ir::SsaDef a, ir::SsaDef b) { return precise(ir::Op::FAdd(F(), a, b)); }
      ir::SsaDef fsub(ir::SsaDef a, ir::SsaDef b) { return precise(ir::Op::FSub(F(), a, b)); }
      ir::SsaDef fmul(ir::SsaDef a, ir::SsaDef b) { return precise(ir::Op::FMul(F(), a, b)); }
      ir::SsaDef fdiv(ir::SsaDef a, ir::SsaDef b) { return precise(ir::Op::FDiv(F(), a, b)); }
      ir::SsaDef fabs(ir::SsaDef a) { return m_b.add(ir::Op::FAbs(F(), a)); }
      ir::SsaDef fneg(ir::SsaDef a) { return m_b.add(ir::Op::FNeg(F(), a)); }
      ir::SsaDef fmax(ir::SsaDef a, ir::SsaDef b) { return precise(ir::Op::FMax(F(), a, b)); }
      ir::SsaDef fmin(ir::SsaDef a, ir::SsaDef b) { return precise(ir::Op::FMin(F(), a, b)); }
      ir::SsaDef fround(ir::SsaDef a) { return precise(ir::Op::FRound(F(), a, ir::RoundMode::eNearestEven)); }
      ir::SsaDef flt(ir::SsaDef a, ir::SsaDef b) { return m_b.add(ir::Op::FLt(B(), a, b)); }
      ir::SsaDef fgt(ir::SsaDef a, ir::SsaDef b) { return m_b.add(ir::Op::FGt(B(), a, b)); }
      ir::SsaDef fge(ir::SsaDef a, ir::SsaDef b) { return m_b.add(ir::Op::FGe(B(), a, b)); }
      ir::SsaDef feq(ir::SsaDef a, ir::SsaDef b) { return m_b.add(ir::Op::FEq(B(), a, b)); }
      ir::SsaDef fisnan(ir::SsaDef a) { return m_b.add(ir::Op::FIsNan(B(), a)); }

      ir::SsaDef iadd(ir::Type t, ir::SsaDef a, ir::SsaDef b) { return m_b.add(ir::Op::IAdd(t, a, b)); }
      ir::SsaDef isub(ir::Type t, ir::SsaDef a, ir::SsaDef b) { return m_b.add(ir::Op::ISub(t, a, b)); }
      ir::SsaDef imul(ir::Type t, ir::SsaDef a, ir::SsaDef b) { return m_b.add(ir::Op::IMul(t, a, b)); }
      ir::SsaDef iand(ir::SsaDef a, ir::SsaDef b) { return m_b.add(ir::Op::IAnd(U(), a, b)); }
      ir::SsaDef ior(ir::SsaDef a, ir::SsaDef b) { return m_b.add(ir::Op::IOr(U(), a, b)); }
      ir::SsaDef ieq(ir::SsaDef a, ir::SsaDef b) { return m_b.add(ir::Op::IEq(B(), a, b)); }
      ir::SsaDef ine(ir::SsaDef a, ir::SsaDef b) { return m_b.add(ir::Op::INe(B(), a, b)); }
      ir::SsaDef slt(ir::SsaDef a, ir::SsaDef b) { return m_b.add(ir::Op::SLt(B(), a, b)); }
      ir::SsaDef sgt(ir::SsaDef a, ir::SsaDef b) { return m_b.add(ir::Op::SGt(B(), a, b)); }
      ir::SsaDef sge(ir::SsaDef a, ir::SsaDef b) { return m_b.add(ir::Op::SGe(B(), a, b)); }
      ir::SsaDef ult(ir::SsaDef a, ir::SsaDef b) { return m_b.add(ir::Op::ULt(B(), a, b)); }
      ir::SsaDef umin(ir::SsaDef a, ir::SsaDef b) { return m_b.add(ir::Op::UMin(U(), a, b)); }
      ir::SsaDef umax(ir::SsaDef a, ir::SsaDef b) { return m_b.add(ir::Op::UMax(U(), a, b)); }
      ir::SsaDef ishl(ir::SsaDef a, ir::SsaDef b) { return m_b.add(ir::Op::IShl(U(), a, b)); }
      ir::SsaDef ushr(ir::SsaDef a, ir::SsaDef b) { return m_b.add(ir::Op::UShr(U(), a, b)); }

      ir::SsaDef band(ir::SsaDef a, ir::SsaDef b) { return m_b.add(ir::Op::BAnd(B(), a, b)); }
      ir::SsaDef bor(ir::SsaDef a, ir::SsaDef b) { return m_b.add(ir::Op::BOr(B(), a, b)); }
      ir::SsaDef bnot(ir::SsaDef a) { return m_b.add(ir::Op::BNot(B(), a)); }
      ir::SsaDef select(ir::Type t, ir::SsaDef c, ir::SsaDef a, ir::SsaDef b) { return m_b.add(ir::Op::Select(t, c, a, b)); }

      ir::SsaDef ftoi(ir::SsaDef a) { return m_b.add(ir::Op::ConvertFtoI(I(), a)); }
      ir::SsaDef itof(ir::SsaDef a) { return precise(ir::Op::ConvertItoF(F(), a)); }
      ir::SsaDef widen(ir::SsaDef a) { return m_b.add(ir::Op::ConvertItoI(L(), a)); }
      ir::SsaDef bitcast(ir::Type t, ir::SsaDef a) { return m_b.add(ir::Op::Cast(t, a)); }

      static ir::Type F() { return ir::Type(ir::ScalarType::eF32); }
      static ir::Type I() { return ir::Type(ir::ScalarType::eI32); }
      static ir::Type U() { return ir::Type(ir::ScalarType::eU32); }
      static ir::Type L() { return ir::Type(ir::ScalarType::eI64); }
      static ir::Type B() { return ir::Type(ir::ScalarType::eBool); }

      /** Begins an if block; returns the construct to end */
      ir::SsaDef beginIf(ir::SsaDef cond) {
        return m_b.add(ir::Op::ScopedIf(ir::SsaDef(), cond));
      }

      void endIf(ir::SsaDef construct) {
        auto end = m_b.add(ir::Op::ScopedEndIf(construct));
        m_b.rewriteOp(construct, ir::Op(m_b.getOp(construct)).setOperand(0u, end));
      }

    private:

      ir::Builder& m_b;

      ir::SsaDef precise(ir::Op op) {
        op.setFlags(ir::OpFlag::ePrecise);
        return m_b.add(std::move(op));
      }

    };


    /** A 2D point in the rasterizer's fixed point */
    struct D3D11TirPoint {
      ir::SsaDef x;
      ir::SsaDef y;
    };


    /** Address into an I/O variable, null if it is a whole scalar */
    ir::SsaDef BuildAddress(D3D11TirIr& ir, const small_vector<uint32_t, 4u>& indices) {
      switch (indices.size()) {
        case 0u: return ir::SsaDef();
        case 1u: return ir.addr(indices[0u]);
        case 2u: return ir.addr(indices[0u], indices[1u]);
        default: return ir.addr(indices[0u], indices[1u], indices[2u]);
      }
    }


    /** A vertex in clip space */
    struct D3D11TirClipVertex {
      ir::SsaDef x;
      ir::SsaDef y;
      ir::SsaDef z;
      ir::SsaDef w;
    };


    /** One edge of the triangle as the rasterizer sees it: the part of
     *  the edge inside the guard band, its two ends in fixed point */
    struct D3D11TirEdge {
      D3D11TirPoint start;
      D3D11TirPoint end;
      /// Whether any of the edge lies inside the guard band
      ir::SsaDef    present;
    };


    /** One plane of the guard band, through the eye: inside where the
     *  coordinate, negated or not, plus the factor times w is positive */
    struct D3D11TirGuardPlane {
      uint32_t   axis;
      bool       negate;
      ir::SsaDef factor;
    };


    /** The viewport and the guard band and transforms derived from it */
    struct D3D11TirView {
      ir::SsaDef x0;
      ir::SsaDef y0;
      ir::SsaDef halfW;
      ir::SsaDef halfH;
      /// Normalized device coordinates per subpixel, and at subpixel 0
      ir::SsaDef scaleX;
      ir::SsaDef offsetX;
      ir::SsaDef scaleY;
      ir::SsaDef offsetY;
      std::array<D3D11TirGuardPlane, 4u> guard;
    };


    /** A convex polygon of up to as many points as it has slots */
    struct D3D11TirPolygon {
      std::vector<D3D11TirPoint> points;
      ir::SsaDef                 count;
    };


    /**
     * \brief Geometry shader feeding the coverage data
     *
     * Passes each triangle of the previous stage on, with the triangle as
     * the rasterizer sees it as flat data for the pixel shader: each edge
     * as its two ends in the rasterizer's fixed point, oriented so that the
     * triangle lies to its left, and its top-left flag. Culls on cull
     * distances, on clip distances of NaN as D3D does and on coordinates of
     * NaN or infinity as D3D may, and drops triangles of no area in fixed
     * point, which D3D does not rasterize.
     *
     * A triangle with a vertex behind the eye or outside the guard band is
     * clipped to the guard band first, as D3D's rasterizer does, each edge
     * on its own from its end inside the guard band, or from the end both
     * triangles sharing it agree on: both clip it to the same points, so
     * that the top-left rule still shares its samples out between them.
     * Its clip distances, and its depth where D3D clips depth, reach the
     * pixel shader as planes in window space; a triangle in fixed point
     * hands them over as values at its vertices over w instead. Every
     * vertex inside the guard band is snapped to the fixed point first, as
     * D3D snaps what it rasterizes, and the plane the pixel shader's
     * inputs, clip distances and depth are interpolated along runs through
     * the snapped vertices.
     *
     * It dilates each triangle, so that every pixel with a sample of the
     * pattern in the triangle gets a fragment: it emits the triangle grown
     * by a square of half a pixel and
     * a margin to each side, whose outline has up to three corners of the
     * square at each vertex, as a strip of nine points. Each point is put on
     * the triangle's plane: with its screen-space barycentrics l, its
     * position is the snapped vertices weighted by l / w, normalized, so
     * that it lies on the subpixel grid, and every
     * input of the pixel shader is extrapolated to it as the pixel shader
     * interpolates that input, so that the rasterizer interpolates the
     * dilated triangle exactly as it would the triangle. A point past the
     * plane's horizon has no place on the plane: it keeps its place on screen
     * and takes the inputs of the nearest point of the triangle.
     *
     * A clipped triangle is not handed to the rasterizer to clip: it emits
     * the viewport's rectangle instead, a pixel wider each way and cut by
     * each of its edges pushed out by the dilation, each point rounded to
     * the subpixel grid and put on the plane as a dilated triangle's.
     */
    class D3D11TirGeometryShaderConverter : public DxvkIrShaderConverter {

    public:

      D3D11TirGeometryShaderConverter(
              std::string                   name,
              std::vector<D3D11TirVarying>  varyings,
        const D3D11TirLayout&               layout,
              bool                          forwardClip,
              float                         dilation,
        const D3D11TirInterpolation&        interpolation)
      : m_name(std::move(name)), m_varyings(std::move(varyings)),
        m_layout(layout), m_forwardClip(forwardClip),
        m_dilation(dilation), m_interpolation(interpolation) { }

      void convertShader(ir::Builder& builder) {
        D3D11TirIr ir(builder);

        m_forwards.clear();
        m_dataOut.clear();
        m_distanceOut.clear();
        m_clipCount = 0u;
        m_cullCount = 0u;

        auto mainFunc = builder.add(ir::Op::Function(ir::ScalarType::eVoid));
        builder.add(ir::Op::FunctionEnd());
        builder.add(ir::Op::DebugName(mainFunc, "main"));

        m_entry = builder.addAfter(ir::SsaDef(), ir::Op::EntryPoint(mainFunc, ir::ShaderStage::eGeometry));
        builder.add(ir::Op::DebugName(m_entry, m_name.c_str()));
        builder.setCursor(mainFunc);

        builder.add(ir::Op::SetGsInstances(m_entry, 1u));
        builder.add(ir::Op::SetGsInputPrimitive(m_entry, ir::PrimitiveType::eTriangles));
        builder.add(ir::Op::SetGsOutputPrimitive(m_entry, ir::PrimitiveType::eTriangles, 0x1u));
        builder.add(ir::Op::SetGsOutputVertices(m_entry, uint32_t(DilatedStrip.size())));

        declareIo(builder);

        auto viewport = builder.add(ir::Op::DclPushData(ir::Type(ir::ScalarType::eF32, 4u),
          m_entry, 0u, ir::ShaderStageMask(ir::ShaderStage::eGeometry)));
        builder.add(ir::Op::DebugName(viewport, "tir_viewport"));

        std::array<ir::SsaDef, 4u> vp = { };

        for (uint32_t i = 0u; i < 4u; i++)
          vp[i] = builder.add(ir::Op::PushDataLoad(D3D11TirIr::F(), viewport, ir.u32(i)));

        loadView(ir, vp);

        auto culled = ir.bnot(ir.band(
          ir.fgt(m_view.halfW, ir.f32(0.0f)),
          ir.fgt(m_view.halfH, ir.f32(0.0f))));

        ir::SsaDef valid = ir.bconst(true);

        for (uint32_t v = 0u; v < 3u; v++) {
          auto& c = m_clip[v];
          c.x = builder.add(ir::Op::InputLoad(D3D11TirIr::F(), m_positionIn, ir.addr(v, 0u)));
          c.y = builder.add(ir::Op::InputLoad(D3D11TirIr::F(), m_positionIn, ir.addr(v, 1u)));
          c.z = builder.add(ir::Op::InputLoad(D3D11TirIr::F(), m_positionIn, ir.addr(v, 2u)));
          c.w = builder.add(ir::Op::InputLoad(D3D11TirIr::F(), m_positionIn, ir.addr(v, 3u)));

          culled = ir.bor(culled, ir.bnot(ir.band(
            ir.band(isFinite(ir, c.x), isFinite(ir, c.y)),
            ir.band(isFinite(ir, c.z), isFinite(ir, c.w)))));

          m_rcpW[v] = ir.fdiv(ir.f32(1.0f), c.w);

          // In the rasterizer's fixed point where it lies in the guard band
          auto window = project(ir, c);

          m_inside[v] = ir.band(ir.fgt(c.w, ir.f32(0.0f)), ir.band(
            ir.flt(ir.fabs(window.x), ir.f32(MaxFixedCoord)),
            ir.flt(ir.fabs(window.y), ir.f32(MaxFixedCoord))));

          m_fixed[v].x = ir.ftoi(ir.select(D3D11TirIr::F(), m_inside[v], window.x, ir.f32(0.0f)));
          m_fixed[v].y = ir.ftoi(ir.select(D3D11TirIr::F(), m_inside[v], window.y, ir.f32(0.0f)));

          auto snapped = normalized(ir, D3D11TirPoint { ir.itof(m_fixed[v].x), ir.itof(m_fixed[v].y) });
          c.x = ir.select(D3D11TirIr::F(), m_inside[v], ir.fmul(snapped.x, c.w), c.x);
          c.y = ir.select(D3D11TirIr::F(), m_inside[v], ir.fmul(snapped.y, c.w), c.y);

          valid = ir.band(valid, m_inside[v]);

          // Scaled by a power of two, which moves no point, so that the
          // products clipping and the planes take stay finite
          m_scale[v] = powerOfTwoScale(ir, ir.fmax(ir.fmax(ir.fabs(c.x), ir.fabs(c.y)), ir.fabs(c.w)));
          m_scaled[v] = D3D11TirClipVertex {
            ir.fmul(c.x, m_scale[v]), ir.fmul(c.y, m_scale[v]),
            ir.fmul(c.z, m_scale[v]), ir.fmul(c.w, m_scale[v]) };
        }

        computeCofactors(ir);

        auto clipFailed = ir.bconst(false);
        std::array<D3D11TirEdge, 3u> edges = { };

        for (uint32_t e = 0u; e < 3u; e++)
          edges[e] = clipEdge(ir, e, (e + 1u) % 3u, clipFailed);

        // Orient the triangle so that its interior lies left of every edge,
        // by its area in fixed point; with fewer than two edges in the guard
        // band it has none there, and by its facing, which D3D derives the
        // same way. The emitted vertices keep the application's order.
        auto count = ir.u32(0u);

        for (const auto& edge : edges)
          count = ir.iadd(D3D11TirIr::U(), count, ir.select(D3D11TirIr::U(), edge.present, ir.u32(1u), ir.u32(0u)));

        auto area = computeArea(ir, edges);
        auto several = ir.ult(ir.u32(1u), count);
        auto single = ir.ieq(count, ir.u32(1u));
        auto facing = ir.bor(ir.flt(m_det, ir.f32(0.0f)), ir.fgt(m_det, ir.f32(0.0f)));

        // With no edge in the guard band it covers all of it or none of it:
        // all of it if the viewport's center lies inside every edge.
        auto contained = facing;

        for (uint32_t i = 0u; i < 3u; i++)
          contained = ir.band(contained, ir.fge(ir.fmul(m_cofactor[i][2u], m_det), ir.f32(0.0f)));

        auto flip = ir.select(D3D11TirIr::B(), several,
          ir.slt(area, ir.i64(0)), ir.fgt(m_det, ir.f32(0.0f)));

        auto degenerate = ir.select(D3D11TirIr::B(), several, ir.ieq(area, ir.i64(0)),
          ir.select(D3D11TirIr::B(), single, ir.bnot(facing), ir.bnot(contained)));

        // Top-left rule, with y pointing down: a left edge runs upwards, a top
        // edge is horizontal and runs to the right. An edge outside the guard
        // band is a point at the origin flagged top-left, which excludes nothing.
        std::vector<ir::SsaDef> data;
        auto flags = ir.select(D3D11TirIr::U(), valid, ir.u32(FlagValid), ir.u32(0u));

        std::array<D3D11TirEdge, 3u> oriented = { };

        for (uint32_t e = 0u; e < 3u; e++) {
          const auto& edge = edges[e];
          auto& out = oriented[e];

          out.start = choose(ir, edge.present, choose(ir, flip, edge.end, edge.start), D3D11TirPoint { ir.i32(0), ir.i32(0) });
          out.end = choose(ir, edge.present, choose(ir, flip, edge.start, edge.end), D3D11TirPoint { ir.i32(0), ir.i32(0) });
          out.present = edge.present;

          auto dx = ir.isub(D3D11TirIr::I(), out.end.x, out.start.x);
          auto dy = ir.isub(D3D11TirIr::I(), out.end.y, out.start.y);

          auto topLeft = ir.bor(ir.bnot(edge.present), ir.bor(ir.slt(dy, ir.i32(0)),
            ir.band(ir.ieq(dy, ir.i32(0)), ir.sgt(dx, ir.i32(0)))));

          flags = ir.ior(flags, ir.select(D3D11TirIr::U(), topLeft,
            ir.u32(1u << (FlagTopLeftShift + e)), ir.u32(0u)));

          data.push_back(ir.bitcast(D3D11TirIr::U(), out.start.x));
          data.push_back(ir.bitcast(D3D11TirIr::U(), out.start.y));
          data.push_back(ir.bitcast(D3D11TirIr::U(), out.end.x));
          data.push_back(ir.bitcast(D3D11TirIr::U(), out.end.y));
        }

        data.push_back(flags);

        for (uint32_t p = 0u; p < m_layout.clipPlanes; p++) {
          std::array<ir::SsaDef, 3u> d = { };

          for (uint32_t v = 0u; v < 3u; v++) {
            d[v] = builder.add(ir::Op::InputLoad(D3D11TirIr::F(), m_clipIn, ir.addr(v, p)));
            culled = ir.bor(culled, ir.fisnan(d[v]));
          }

          appendPlane(ir, data, valid, d);
        }

        if (m_layout.depthClip)
          appendPlane(ir, data, valid, { m_clip[0u].z, m_clip[1u].z, m_clip[2u].z });

        for (uint32_t c = 0u; c < m_cullCount; c++) {
          ir::SsaDef out = ir.bconst(true);

          for (uint32_t v = 0u; v < 3u; v++) {
            auto d = builder.add(ir::Op::InputLoad(D3D11TirIr::F(), m_cullIn, ir.addr(v, c)));
            out = ir.band(out, ir.bnot(ir.fge(d, ir.f32(0.0f))));
          }

          culled = ir.bor(culled, out);
        }

        auto emit = ir.bnot(ir.bor(ir.bor(culled, degenerate), clipFailed));
        auto block = ir.beginIf(emit);

        auto outputs = loadOutputs(ir);

        auto whole = ir.beginIf(valid);

        std::array<D3D11TirPoint, 3u> vertices = { m_fixed[0u],
          choose(ir, flip, m_fixed[2u], m_fixed[1u]),
          choose(ir, flip, m_fixed[1u], m_fixed[2u]) };

        auto orientedArea = ir.select(D3D11TirIr::L(), flip, ir.isub(D3D11TirIr::L(), ir.i64(0), area), area);
        emitDilated(ir, outputs, vertices, orientedArea, flip, data);

        ir.endIf(whole);

        auto clipped = ir.beginIf(ir.bnot(valid));
        emitClippedOutline(ir, outputs, oriented, flip, data);
        ir.endIf(clipped);

        ir.endIf(block);

        builder.add(ir::Op::Return());
      }

      uint32_t determineResourceIndex(
              ir::ShaderStage           stage,
              ir::ScalarType            type,
              uint32_t                  regSpace,
              uint32_t                  regIndex) const {
        return -1u;
      }

      void dumpSource(const std::string& path) const { }

      std::string getDebugName() const {
        return m_name;
      }

    private:

      struct Forward {
        const D3D11TirVarying* varying;
        ir::SsaDef input;
        ir::SsaDef output;
      };

      /** How a dilated triangle's vertices get an output */
      enum class Extrapolation {
        /// The position, on the triangle's plane where it has one
        ePosition,
        /// Along the triangle's plane, interpolated with perspective
        ePlane,
        /// In screen space, interpolated without perspective
        eScreen,
        /// Not at all, the provoking vertex's value
        eFlat,
      };

      /** One scalar output with its value at each vertex */
      struct Output {
        ir::SsaDef                  output;
        ir::SsaDef                  address;
        Extrapolation               extrapolation;
        std::array<ir::SsaDef, 3u>  values;
      };

      /** Weights of the vertices for a point of the outline */
      struct PlaneWeights {
        /// Weights of the vertices' positions
        std::array<ir::SsaDef, 3u> position;
        /// Weights of the inputs interpolated with perspective
        std::array<ir::SsaDef, 3u> attributes;
      };

      /** The point of the triangle whose inputs a point past the
       *  plane's horizon takes, as weights of the vertices, and 1 / w */
      struct NearestPoint {
        std::array<ir::SsaDef, 3u> weights;
        ir::SsaDef                 rcpW;
      };

      std::string                   m_name;
      std::vector<D3D11TirVarying>  m_varyings;
      D3D11TirLayout                m_layout;
      bool                          m_forwardClip;
      float                         m_dilation;
      D3D11TirInterpolation         m_interpolation;

      ir::SsaDef                    m_entry;
      ir::SsaDef                    m_positionIn;
      ir::SsaDef                    m_clipIn;
      ir::SsaDef                    m_cullIn;
      uint32_t                      m_clipCount = 0u;
      uint32_t                      m_cullCount = 0u;
      ir::SsaDef                    m_primitiveIdIn;
      ir::SsaDef                    m_primitiveIdOut;
      std::vector<ir::SsaDef>       m_dataOut;
      std::vector<ir::SsaDef>       m_distanceOut;
      std::vector<Forward>          m_forwards;

      D3D11TirView                  m_view = { };
      std::array<D3D11TirClipVertex, 3u> m_clip = { };
      std::array<D3D11TirClipVertex, 3u> m_scaled = { };
      std::array<ir::SsaDef, 3u>    m_scale = { };
      std::array<ir::SsaDef, 3u>    m_rcpW = { };
      std::array<ir::SsaDef, 3u>    m_inside = { };
      std::array<D3D11TirPoint, 3u> m_fixed = { };
      std::array<std::array<ir::SsaDef, 3u>, 3u> m_cofactor = { };
      ir::SsaDef                    m_det;
      ir::SsaDef                    m_rcpDet;

      void declareIo(ir::Builder& builder) {
        for (const auto& v : m_varyings) {
          auto inputType = v.type;
          inputType.addArrayDimension(3u);

          ir::SsaDef input = v.isBuiltIn
            ? builder.add(ir::Op::DclInputBuiltIn(inputType, m_entry, v.builtIn))
            : builder.add(ir::Op::DclInput(inputType, m_entry, v.location, v.component));

          if (v.isBuiltIn) {
            if (v.builtIn == ir::BuiltIn::ePosition)
              m_positionIn = input;

            if (v.builtIn == ir::BuiltIn::eClipDistance) {
              m_clipIn = input;
              m_clipCount = v.type.getArraySize(0u);
            }

            if (v.builtIn == ir::BuiltIn::eCullDistance) {
              m_cullIn = input;
              m_cullCount = v.type.getArraySize(0u);
            }
          }

          // Dilated geometry hands the pixel shader clip and cull distances
          // as ordinary inputs, which the rasterizer neither clips nor culls at.
          bool forward = v.isBuiltIn
            ? v.builtIn == ir::BuiltIn::ePosition
            : v.location < m_layout.location;

          if (!forward)
            continue;

          ir::SsaDef output = v.isBuiltIn
            ? builder.add(ir::Op::DclOutputBuiltIn(v.type, m_entry, v.builtIn, 0u))
            : builder.add(ir::Op::DclOutput(v.type, m_entry, v.location, v.component, 0u));

          builder.setOpFlags(output, v.flags);
          m_forwards.push_back({ &v, input, output });
        }

        m_primitiveIdIn = builder.add(ir::Op::DclInputBuiltIn(
          ir::Type(ir::ScalarType::eU32), m_entry, ir::BuiltIn::ePrimitiveId));
        m_primitiveIdOut = builder.add(ir::Op::DclOutputBuiltIn(
          ir::Type(ir::ScalarType::eU32), m_entry, ir::BuiltIn::ePrimitiveId, 0u));

        for (uint32_t i = m_layout.location; i < m_layout.distanceLocation(); i++) {
          auto data = builder.add(ir::Op::DclOutput(ir::Type(ir::ScalarType::eU32, 4u),
            m_entry, i, 0u, 0u));
          builder.add(ir::Op::DebugName(data, "tir_coverage"));
          m_dataOut.push_back(data);
        }

        for (uint32_t i = m_layout.distanceLocation(); i < m_layout.location + m_layout.locationCount(); i++) {
          auto distance = builder.add(ir::Op::DclOutput(ir::Type(ir::ScalarType::eF32, 4u),
            m_entry, i, 0u, 0u));
          builder.add(ir::Op::DebugName(distance, "tir_distances"));
          m_distanceOut.push_back(distance);
        }
      }

      void loadView(D3D11TirIr& ir, const std::array<ir::SsaDef, 4u>& vp) {
        m_view.x0 = vp[0u];
        m_view.y0 = vp[1u];
        m_view.halfW = ir.fmul(vp[2u], ir.f32(0.5f));
        m_view.halfH = ir.fmul(vp[3u], ir.f32(0.5f));

        // x = (px / 256 - x0) / halfW - 1, y = 1 - (py / 256 - y0) / halfH
        m_view.scaleX = ir.fdiv(ir.f32(1.0f), ir.fmul(m_view.halfW, ir.f32(SubpixelScale)));
        m_view.offsetX = ir.fsub(ir.fneg(ir.fdiv(m_view.x0, m_view.halfW)), ir.f32(1.0f));
        m_view.scaleY = ir.fdiv(ir.f32(-1.0f), ir.fmul(m_view.halfH, ir.f32(SubpixelScale)));
        m_view.offsetY = ir.fadd(ir.f32(1.0f), ir.fdiv(m_view.y0, m_view.halfH));

        // The guard band's edges, -G and G in window coordinates, as x / w and y / w
        auto left = ir.fsub(ir.fdiv(ir.fsub(ir.f32(-GuardBand), m_view.x0), m_view.halfW), ir.f32(1.0f));
        auto right = ir.fsub(ir.fdiv(ir.fsub(ir.f32(GuardBand), m_view.x0), m_view.halfW), ir.f32(1.0f));
        auto bottom = ir.fsub(ir.f32(1.0f), ir.fdiv(ir.fsub(ir.f32(GuardBand), m_view.y0), m_view.halfH));
        auto top = ir.fadd(ir.f32(1.0f), ir.fdiv(ir.fadd(ir.f32(GuardBand), m_view.y0), m_view.halfH));

        m_view.guard = {{
          { 0u, false, ir.fneg(left) },
          { 0u, true,  right },
          { 1u, false, ir.fneg(bottom) },
          { 1u, true,  top },
        }};
      }

      /** Window coordinates in subpixels, rounded to nearest even */
      D3D11TirPoint project(D3D11TirIr& ir, const D3D11TirClipVertex& c) {
        auto wx = ir.fadd(ir.fmul(ir.fadd(ir.fdiv(c.x, c.w), ir.f32(1.0f)), m_view.halfW), m_view.x0);
        auto wy = ir.fadd(ir.fmul(ir.fsub(ir.f32(1.0f), ir.fdiv(c.y, c.w)), m_view.halfH), m_view.y0);

        return D3D11TirPoint {
          ir.fround(ir.fmul(wx, ir.f32(SubpixelScale))),
          ir.fround(ir.fmul(wy, ir.f32(SubpixelScale))) };
      }

      static ir::SsaDef isFinite(D3D11TirIr& ir, ir::SsaDef value) {
        return ir.fge(ir.f32(std::numeric_limits<float>::max()), ir.fabs(value));
      }

      /** 2^n with the largest of a vertex's x, y and w times it in [2, 4) */
      static ir::SsaDef powerOfTwoScale(D3D11TirIr& ir, ir::SsaDef magnitude) {
        auto exponent = ir.iand(ir.ushr(ir.bitcast(D3D11TirIr::U(), magnitude), ir.u32(23u)), ir.u32(0xffu));
        exponent = ir.umin(ir.umax(exponent, ir.u32(1u)), ir.u32(254u));

        return ir.bitcast(D3D11TirIr::F(), ir.ishl(ir.isub(D3D11TirIr::U(), ir.u32(255u), exponent), ir.u32(23u)));
      }

      /**
       * \brief The inverse of the vertices' x, y and w, up to its determinant
       *
       * Row i, times a point's normalized device coordinates (x, y, 1),
       * is vertex i's barycentric weight in clip space of the point of the
       * triangle's plane that projects there, times that point's 1 / w,
       * which needs no vertex in front of the eye. Every scaled vertex
       * scales its row's weight alike, which the scale undoes.
       */
      void computeCofactors(D3D11TirIr& ir) {
        for (uint32_t i = 0u; i < 3u; i++) {
          const auto& a = m_scaled[(i + 1u) % 3u];
          const auto& b = m_scaled[(i + 2u) % 3u];

          m_cofactor[i] = {
            ir.fsub(ir.fmul(a.y, b.w), ir.fmul(a.w, b.y)),
            ir.fsub(ir.fmul(a.w, b.x), ir.fmul(a.x, b.w)),
            ir.fsub(ir.fmul(a.x, b.y), ir.fmul(a.y, b.x)) };
        }

        m_det = ir.fadd(ir.fadd(
          ir.fmul(m_scaled[0u].x, m_cofactor[0u][0u]),
          ir.fmul(m_scaled[0u].y, m_cofactor[0u][1u])),
          ir.fmul(m_scaled[0u].w, m_cofactor[0u][2u]));

        m_rcpDet = ir.fdiv(ir.f32(1.0f), m_det);
      }

      D3D11TirPoint normalized(D3D11TirIr& ir, const D3D11TirPoint& point) {
        return D3D11TirPoint {
          ir.fadd(ir.fmul(point.x, m_view.scaleX), m_view.offsetX),
          ir.fadd(ir.fmul(point.y, m_view.scaleY), m_view.offsetY) };
      }

      /** The scaled vertices' weights, times 1 / w, of the point
       *  of the plane that projects to a point in subpixels */
      std::array<ir::SsaDef, 3u> scaledWeightsAt(D3D11TirIr& ir, const D3D11TirPoint& point) {
        auto ndc = normalized(ir, point);

        std::array<ir::SsaDef, 3u> weights = { };

        for (uint32_t i = 0u; i < 3u; i++) {
          weights[i] = ir.fmul(ir.fadd(ir.fadd(
            ir.fmul(m_cofactor[i][0u], ndc.x),
            ir.fmul(m_cofactor[i][1u], ndc.y)),
            m_cofactor[i][2u]), m_rcpDet);
        }

        return weights;
      }

      static D3D11TirPoint choose(D3D11TirIr& ir, ir::SsaDef cond, const D3D11TirPoint& a, const D3D11TirPoint& b) {
        auto type = ir.b().getOp(a.x).getType();

        return D3D11TirPoint {
          ir.select(type, cond, a.x, b.x),
          ir.select(type, cond, a.y, b.y) };
      }

      static D3D11TirClipVertex choose(D3D11TirIr& ir, ir::SsaDef cond, const D3D11TirClipVertex& a, const D3D11TirClipVertex& b) {
        return D3D11TirClipVertex {
          ir.select(D3D11TirIr::F(), cond, a.x, b.x),
          ir.select(D3D11TirIr::F(), cond, a.y, b.y),
          ir.select(D3D11TirIr::F(), cond, a.z, b.z),
          ir.select(D3D11TirIr::F(), cond, a.w, b.w) };
      }

      /** Whether a vertex precedes another in an order of x, then y, w and z */
      static ir::SsaDef precedes(D3D11TirIr& ir, const D3D11TirClipVertex& a, const D3D11TirClipVertex& b) {
        auto less = ir.flt(a.z, b.z);
        less = ir.bor(ir.flt(a.w, b.w), ir.band(ir.feq(a.w, b.w), less));
        less = ir.bor(ir.flt(a.y, b.y), ir.band(ir.feq(a.y, b.y), less));
        return ir.bor(ir.flt(a.x, b.x), ir.band(ir.feq(a.x, b.x), less));
      }

      ir::SsaDef guardDistance(D3D11TirIr& ir, const D3D11TirGuardPlane& plane, const D3D11TirClipVertex& v) {
        auto coord = plane.axis ? v.y : v.x;
        return ir.fadd(plane.negate ? ir.fneg(coord) : coord, ir.fmul(plane.factor, v.w));
      }

      /**
       * \brief Clips an edge to the guard band
       *
       * An edge with both ends inside keeps them. Otherwise it runs from
       * its end inside, or from its end first in an order of the two
       * vertices, so that both triangles sharing it compute the same
       * points, and its part inside every plane of the guard band is
       * snapped to fixed point. A point of NaN makes the triangle culled.
       */
      D3D11TirEdge clipEdge(D3D11TirIr& ir, uint32_t a, uint32_t b, ir::SsaDef& failed) {
        auto F = D3D11TirIr::F();

        auto both = ir.band(m_inside[a], m_inside[b]);
        auto swap = ir.band(ir.bnot(m_inside[a]), ir.bor(m_inside[b], precedes(ir, m_clip[b], m_clip[a])));

        auto p = choose(ir, swap, m_scaled[b], m_scaled[a]);
        auto q = choose(ir, swap, m_scaled[a], m_scaled[b]);
        auto pInside = ir.select(D3D11TirIr::B(), swap, m_inside[b], m_inside[a]);
        auto pFixed = choose(ir, swap, m_fixed[b], m_fixed[a]);

        auto tLo = ir.f32(0.0f);
        auto tHi = ir.f32(1.0f);
        auto empty = ir.bconst(false);

        for (const auto& plane : m_view.guard) {
          auto dp = guardDistance(ir, plane, p);
          auto dq = guardDistance(ir, plane, q);

          // An end inside the guard band stays inside, however w rounds
          dp = ir.select(F, pInside, ir.fmax(dp, ir.f32(0.0f)), dp);

          auto pIn = ir.fge(dp, ir.f32(0.0f));
          auto qIn = ir.fge(dq, ir.f32(0.0f));
          auto t = ir.fdiv(dp, ir.fsub(dp, dq));

          empty = ir.bor(empty, ir.bnot(ir.bor(pIn, qIn)));
          tHi = ir.select(F, ir.band(pIn, ir.bnot(qIn)), ir.fmin(tHi, t), tHi);
          tLo = ir.select(F, ir.band(ir.bnot(pIn), qIn), ir.fmax(tLo, t), tLo);
        }

        empty = ir.bor(empty, ir.fgt(tLo, tHi));

        ir::SsaDef nan = ir.bconst(false);
        auto from = choose(ir, pInside, pFixed, snapClipPoint(ir, p, q, tLo, nan));
        auto to = snapClipPoint(ir, p, q, tHi, nan);

        failed = ir.bor(failed, ir.band(nan, ir.bnot(ir.bor(both, empty))));

        D3D11TirEdge edge = { };
        edge.start = choose(ir, both, m_fixed[a], choose(ir, swap, to, from));
        edge.end = choose(ir, both, m_fixed[b], choose(ir, swap, from, to));

        auto point = ir.band(
          ir.ieq(edge.start.x, edge.end.x),
          ir.ieq(edge.start.y, edge.end.y));

        edge.present = ir.bnot(ir.bor(ir.band(empty, ir.bnot(both)), point));
        return edge;
      }

      /** The point a fraction t of the way along an edge, in fixed point,
       *  held to the guard band where rounding moved it past */
      D3D11TirPoint snapClipPoint(D3D11TirIr& ir, const D3D11TirClipVertex& p, const D3D11TirClipVertex& q, ir::SsaDef t, ir::SsaDef& nan) {
        D3D11TirClipVertex point = { };
        point.x = ir.fadd(p.x, ir.fmul(t, ir.fsub(q.x, p.x)));
        point.y = ir.fadd(p.y, ir.fmul(t, ir.fsub(q.y, p.y)));
        point.w = ir.fadd(p.w, ir.fmul(t, ir.fsub(q.w, p.w)));

        auto window = project(ir, point);
        nan = ir.bor(nan, ir.bor(ir.fisnan(window.x), ir.fisnan(window.y)));

        auto limit = ir.f32(MaxFixedCoord - 1.0f);

        return D3D11TirPoint {
          ir.ftoi(ir.fmin(ir.fmax(window.x, ir.fneg(limit)), limit)),
          ir.ftoi(ir.fmin(ir.fmax(window.y, ir.fneg(limit)), limit)) };
      }

      /** Twice the signed area, in fixed point, of the polygon the edges
       *  inside the guard band outline, corners on the guard band cut */
      ir::SsaDef computeArea(D3D11TirIr& ir, const std::array<D3D11TirEdge, 3u>& edges) {
        auto cross = [&ir] (const D3D11TirPoint& a, const D3D11TirPoint& b) {
          return ir.isub(D3D11TirIr::L(),
            ir.imul(D3D11TirIr::L(), ir.widen(a.x), ir.widen(b.y)),
            ir.imul(D3D11TirIr::L(), ir.widen(a.y), ir.widen(b.x)));
        };

        auto area = ir.i64(0);

        for (uint32_t e = 0u; e < 3u; e++) {
          const auto& edge = edges[e];
          const auto& second = edges[(e + 1u) % 3u];
          const auto& third = edges[(e + 2u) % 3u];

          auto next = choose(ir, second.present, second.start, choose(ir, third.present, third.start, edge.start));
          auto term = ir.iadd(D3D11TirIr::L(), cross(edge.start, edge.end), cross(edge.end, next));

          area = ir.iadd(D3D11TirIr::L(), area, ir.select(D3D11TirIr::L(), edge.present, term, ir.i64(0)));
        }

        return area;
      }

      /**
       * \brief Appends a plane the pixel shader tests each sample against
       *
       * For a triangle in fixed point, the value at the vertex opposite
       * each edge, over w: the pixel shader weights them by the edge
       * functions. Otherwise the plane through the values at the vertices,
       * over w, as a function of window coordinates in subpixels: the
       * vertices weighted as the point of the plane there projects.
       */
      void appendPlane(D3D11TirIr& ir, std::vector<ir::SsaDef>& data, ir::SsaDef valid, const std::array<ir::SsaDef, 3u>& values) {
        std::array<ir::SsaDef, 3u> sum = { ir.f32(0.0f), ir.f32(0.0f), ir.f32(0.0f) };

        for (uint32_t v = 0u; v < 3u; v++) {
          auto scaled = ir.fmul(values[v], m_scale[v]);

          for (uint32_t c = 0u; c < 3u; c++)
            sum[c] = ir.fadd(sum[c], ir.fmul(scaled, m_cofactor[v][c]));
        }

        for (uint32_t c = 0u; c < 3u; c++)
          sum[c] = ir.fmul(sum[c], m_rcpDet);

        std::array<ir::SsaDef, 3u> plane = {
          ir.fmul(sum[0u], m_view.scaleX),
          ir.fmul(sum[1u], m_view.scaleY),
          ir.fadd(ir.fadd(ir.fmul(sum[0u], m_view.offsetX), ir.fmul(sum[1u], m_view.offsetY)), sum[2u]) };

        for (uint32_t e = 0u; e < 3u; e++) {
          uint32_t opposite = (e + 2u) % 3u;
          auto atVertex = ir.fmul(values[opposite], m_rcpW[opposite]);
          data.push_back(ir.bitcast(D3D11TirIr::U(), ir.select(D3D11TirIr::F(), valid, atVertex, plane[e])));
        }
      }

      /** Clip distances, then cull distances, then zero */
      ir::SsaDef loadDistance(D3D11TirIr& ir, uint32_t vertex, uint32_t index) {
        auto& builder = ir.b();

        if (index < m_clipCount)
          return builder.add(ir::Op::InputLoad(D3D11TirIr::F(), m_clipIn, ir.addr(vertex, index)));

        if (index - m_clipCount < m_cullCount)
          return builder.add(ir::Op::InputLoad(D3D11TirIr::F(), m_cullIn, ir.addr(vertex, index - m_clipCount)));

        return ir.f32(0.0f);
      }

      Extrapolation extrapolationOf(const D3D11TirVarying& varying, uint32_t element, uint32_t component) const {
        if (varying.isBuiltIn)
          return Extrapolation::ePosition;

        if (varying.type.getBaseType(0u).getBaseType() != ir::ScalarType::eF32)
          return Extrapolation::eFlat;

        uint32_t location = varying.location + element;
        uint32_t index = varying.component + component;

        if (m_interpolation.isFlat(location, index))
          return Extrapolation::eFlat;

        if (m_interpolation.isNoPerspective(location, index))
          return Extrapolation::eScreen;

        return Extrapolation::ePlane;
      }

      std::vector<Output> loadOutputs(D3D11TirIr& ir) {
        auto& builder = ir.b();

        std::vector<Output> outputs;

        for (const auto& f : m_forwards) {
          const auto& type = f.varying->type;

          uint32_t elements = type.isArrayType() ? type.getArraySize(0u) : 1u;
          uint32_t components = type.getBaseType(0u).getVectorSize();
          auto scalarType = ir::Type(type.getBaseType(0u).getBaseType());

          for (uint32_t e = 0u; e < elements; e++) {
            for (uint32_t c = 0u; c < components; c++) {
              small_vector<uint32_t, 4u> dst;

              if (type.isArrayType())
                dst.push_back(e);

              if (components > 1u)
                dst.push_back(c);

              Output output = { };
              output.output = f.output;
              output.address = BuildAddress(ir, dst);
              output.extrapolation = extrapolationOf(*f.varying, e, c);

              for (uint32_t v = 0u; v < 3u; v++) {
                if (f.varying->isBuiltIn) {
                  std::array<ir::SsaDef, 4u> position = { m_clip[v].x, m_clip[v].y, m_clip[v].z, m_clip[v].w };
                  output.values[v] = position[c];
                  continue;
                }

                small_vector<uint32_t, 4u> src;
                src.push_back(v);

                for (uint32_t index : dst)
                  src.push_back(index);

                output.values[v] = builder.add(ir::Op::InputLoad(scalarType, f.input, BuildAddress(ir, src)));
              }

              outputs.push_back(output);
            }
          }
        }

        for (uint32_t i = 0u; i < 4u * m_distanceOut.size(); i++) {
          Output output = { };
          output.output = m_distanceOut[i / 4u];
          output.address = ir.u32(i % 4u);
          output.extrapolation = m_interpolation.distancesNoPerspective
            ? Extrapolation::eScreen : Extrapolation::ePlane;

          for (uint32_t v = 0u; v < 3u; v++)
            output.values[v] = loadDistance(ir, v, i);

          outputs.push_back(output);
        }

        return outputs;
      }

      void emitCoverageData(
              D3D11TirIr&                 ir,
        const std::vector<ir::SsaDef>&    data) {
        auto& builder = ir.b();

        auto primitiveId = builder.add(ir::Op::InputLoad(D3D11TirIr::U(), m_primitiveIdIn, ir::SsaDef()));
        builder.add(ir::Op::OutputStore(m_primitiveIdOut, ir::SsaDef(), primitiveId));

        for (uint32_t i = 0u; i < 4u * m_dataOut.size(); i++) {
          auto value = i < data.size() ? data[i] : ir.u32(0u);
          builder.add(ir::Op::OutputStore(m_dataOut[i / 4u], ir.u32(i % 4u), value));
        }
      }

      /** Emits a point of an outline with every output extrapolated to it */
      void emitPoint(
              D3D11TirIr&                     ir,
        const std::vector<Output>&            outputs,
        const std::array<ir::SsaDef, 3u>&     screen,
        const PlaneWeights&                   plane,
        const std::vector<ir::SsaDef>&        data) {
        auto& builder = ir.b();

        for (const auto& output : outputs) {
          const auto& weights = output.extrapolation == Extrapolation::ePosition ? plane.position
                              : output.extrapolation == Extrapolation::ePlane ? plane.attributes
                              : screen;

          auto value = output.extrapolation == Extrapolation::eFlat
            ? output.values[0u]
            : ir.fadd(ir.fadd(
                ir.fmul(weights[0u], output.values[0u]),
                ir.fmul(weights[1u], output.values[1u])),
                ir.fmul(weights[2u], output.values[2u]));

          builder.add(ir::Op::OutputStore(output.output, output.address, value));
        }

        emitCoverageData(ir, data);
        builder.add(ir::Op::EmitVertex(0u));
      }

      void emitDilated(
              D3D11TirIr&                     ir,
        const std::vector<Output>&            outputs,
        const std::array<D3D11TirPoint, 3u>&  oriented,
              ir::SsaDef                      area,
              ir::SsaDef                      flip,
        const std::vector<ir::SsaDef>&        data) {
        auto& builder = ir.b();

        auto outline = computeOutline(ir, oriented, area);

        // Back to the application's vertex order
        for (auto& weights : outline) {
          auto w1 = ir.select(D3D11TirIr::F(), flip, weights[2u], weights[1u]);
          auto w2 = ir.select(D3D11TirIr::F(), flip, weights[1u], weights[2u]);

          weights[1u] = w1;
          weights[2u] = w2;
        }

        // The outline runs the oriented way round; walked backwards for a
        // flipped triangle, the strip keeps the triangle's facing.
        for (uint32_t i = 0u; i < DilatedStrip.size(); i++) {
          const auto& forwards = outline[DilatedStrip[i]];
          const auto& backwards = outline[DilatedStrip.size() - 1u - DilatedStrip[i]];

          std::array<ir::SsaDef, 3u> screen = { };
          std::array<ir::SsaDef, 3u> perspective = { };

          for (uint32_t v = 0u; v < 3u; v++) {
            screen[v] = ir.select(D3D11TirIr::F(), flip, backwards[v], forwards[v]);
            perspective[v] = ir.fmul(screen[v], m_rcpW[v]);
          }

          emitPoint(ir, outputs, screen, computePlaneWeights(ir, perspective, nearestPoint(ir, screen)), data);
        }

        builder.add(ir::Op::EmitPrimitive(0u));
      }

      /**
       * \brief Outline of the dilated triangle
       *
       * Three points per oriented vertex, in order around the triangle,
       * as the screen-space barycentrics of the oriented vertices. Edge e
       * runs from vertex e to the next with the interior to its left, so
       * (dy, -dx) points out of it, and the square's corner farthest that
       * way, (sign dy, sign -dx), lies on the outline at both its ends. At
       * a vertex the outline turns from the incoming edge's corner to the
       * outgoing edge's, through the corner between them where those two
       * are opposite. The weight of the vertex opposite edge e changes by
       * (-dy, dx) / area per subpixel.
       */
      std::array<std::array<ir::SsaDef, 3u>, DilatedStrip.size()> computeOutline(
              D3D11TirIr&                     ir,
        const std::array<D3D11TirPoint, 3u>&  oriented,
              ir::SsaDef                      area) {
        auto scale = ir.fdiv(ir.f32(m_dilation), ir.itof(area));

        std::array<ir::SsaDef, 3u> cornerX = { };
        std::array<ir::SsaDef, 3u> cornerY = { };
        std::array<ir::SsaDef, 3u> slopeX = { };
        std::array<ir::SsaDef, 3u> slopeY = { };

        for (uint32_t e = 0u; e < 3u; e++) {
          const auto& a = oriented[e];
          const auto& b = oriented[(e + 1u) % 3u];

          auto dx = ir.isub(D3D11TirIr::I(), b.x, a.x);
          auto dy = ir.isub(D3D11TirIr::I(), b.y, a.y);

          cornerX[e] = ir.select(D3D11TirIr::F(), ir.sge(dy, ir.i32(0)), ir.f32(1.0f), ir.f32(-1.0f));
          cornerY[e] = ir.select(D3D11TirIr::F(), ir.sge(ir.i32(0), dx), ir.f32(1.0f), ir.f32(-1.0f));

          uint32_t opposite = (e + 2u) % 3u;
          slopeX[opposite] = ir.fmul(ir.fneg(ir.itof(dy)), scale);
          slopeY[opposite] = ir.fmul(ir.itof(dx), scale);
        }

        std::array<std::array<ir::SsaDef, 3u>, DilatedStrip.size()> outline = { };

        for (uint32_t k = 0u; k < 3u; k++) {
          uint32_t in = (k + 2u) % 3u;
          uint32_t out = k;

          auto opposite = ir.band(
            ir.flt(ir.fmul(cornerX[in], cornerX[out]), ir.f32(0.0f)),
            ir.flt(ir.fmul(cornerY[in], cornerY[out]), ir.f32(0.0f)));

          std::array<std::array<ir::SsaDef, 2u>, 3u> corners = {{
            {{ cornerX[in], cornerY[in] }},
            {{ ir.select(D3D11TirIr::F(), opposite, ir.fneg(cornerY[in]), cornerX[in]),
               ir.select(D3D11TirIr::F(), opposite, cornerX[in], cornerY[in]) }},
            {{ cornerX[out], cornerY[out] }},
          }};

          for (uint32_t s = 0u; s < corners.size(); s++) {
            for (uint32_t v = 0u; v < 3u; v++) {
              auto weight = ir.fadd(
                ir.fmul(corners[s][0u], slopeX[v]),
                ir.fmul(corners[s][1u], slopeY[v]));

              outline[3u * k + s][v] = v == k ? ir.fadd(ir.f32(1.0f), weight) : weight;
            }
          }
        }

        return outline;
      }

      /** The point of the triangle nearest to a point with
       *  screen-space barycentrics screen, which clamps them */
      NearestPoint nearestPoint(
              D3D11TirIr&                     ir,
        const std::array<ir::SsaDef, 3u>&     screen) {
        auto clampedSum = ir.f32(0.0f);

        std::array<ir::SsaDef, 3u> clamped = { };

        for (uint32_t v = 0u; v < 3u; v++) {
          clamped[v] = ir.fmax(screen[v], ir.f32(0.0f));
          clampedSum = ir.fadd(clampedSum, clamped[v]);
        }

        NearestPoint nearest = { };
        nearest.rcpW = ir.f32(0.0f);

        for (uint32_t v = 0u; v < 3u; v++) {
          clamped[v] = ir.fmul(ir.fdiv(clamped[v], clampedSum), m_rcpW[v]);
          nearest.rcpW = ir.fadd(nearest.rcpW, clamped[v]);
        }

        for (uint32_t v = 0u; v < 3u; v++)
          nearest.weights[v] = ir.fdiv(clamped[v], nearest.rcpW);

        return nearest;
      }

      /**
       * \brief Weights of a point on the triangle's plane
       *
       * The point on the plane is the vertices weighted by perspective,
       * their screen-space barycentrics over their w, over its sum, the
       * plane's 1 / w there. Where that sum is not positive, the point lies
       * past the plane's horizon and has no position on it, nor do inputs
       * interpolated with perspective have a value there. Its position then
       * keeps its place on screen at the w of the nearest point of the
       * triangle, whose inputs it takes, so that every pixel the outline
       * covers still gets a fragment.
       */
      PlaneWeights computePlaneWeights(
              D3D11TirIr&                     ir,
        const std::array<ir::SsaDef, 3u>&     perspective,
        const NearestPoint&                   nearest) {
        auto sum = ir.f32(0.0f);
        auto magnitude = ir.f32(0.0f);

        for (uint32_t v = 0u; v < 3u; v++) {
          sum = ir.fadd(sum, perspective[v]);
          magnitude = ir.fadd(magnitude, ir.fabs(perspective[v]));
        }

        auto beyond = ir.bnot(ir.fgt(sum, ir.fmul(magnitude, ir.f32(HorizonMargin))));
        auto rcpPlaneW = ir.fdiv(ir.f32(1.0f), ir.select(D3D11TirIr::F(), beyond, nearest.rcpW, sum));

        PlaneWeights weights = { };

        for (uint32_t v = 0u; v < 3u; v++) {
          weights.position[v] = ir.fmul(perspective[v], rcpPlaneW);
          weights.attributes[v] = ir.select(D3D11TirIr::F(), beyond,
            nearest.weights[v], weights.position[v]);
        }

        return weights;
      }

      /**
       * \brief Emits the outline of a clipped triangle
       *
       * The viewport's rectangle and a pixel around it, cut by each edge
       * pushed out by the margin, as a strip of up to seven points. Each
       * point is rounded to the subpixel grid, so that the rasterizer moves
       * none, and put on the triangle's plane through the weights its
       * normalized device coordinates give the vertices, which holds for
       * vertices behind the eye too; a point past the plane's horizon takes
       * the inputs of the start of the first edge in the guard band.
       */
      void emitClippedOutline(
              D3D11TirIr&                     ir,
        const std::vector<Output>&            outputs,
        const std::array<D3D11TirEdge, 3u>&   edges,
              ir::SsaDef                      flip,
        const std::vector<ir::SsaDef>&        data) {
        auto& builder = ir.b();

        auto pixel = ir.f32(1.0f);
        auto left = ir.fmul(ir.fsub(m_view.x0, pixel), ir.f32(SubpixelScale));
        auto top = ir.fmul(ir.fsub(m_view.y0, pixel), ir.f32(SubpixelScale));
        auto right = ir.fmul(ir.fadd(ir.fadd(m_view.x0, ir.fadd(m_view.halfW, m_view.halfW)), pixel), ir.f32(SubpixelScale));
        auto bottom = ir.fmul(ir.fadd(ir.fadd(m_view.y0, ir.fadd(m_view.halfH, m_view.halfH)), pixel), ir.f32(SubpixelScale));

        D3D11TirPolygon polygon = { };
        polygon.points = { { left, top }, { right, top }, { right, bottom }, { left, bottom } };
        polygon.count = ir.u32(4u);

        for (const auto& edge : edges)
          polygon = cutPolygon(ir, polygon, edge);

        D3D11TirPoint center = {
          ir.fmul(ir.fadd(m_view.x0, m_view.halfW), ir.f32(SubpixelScale)),
          ir.fmul(ir.fadd(m_view.y0, m_view.halfH), ir.f32(SubpixelScale)) };

        auto reference = center;

        for (uint32_t e = 3u; e-- > 0u; ) {
          D3D11TirPoint start = { ir.itof(edges[e].start.x), ir.itof(edges[e].start.y) };
          reference = choose(ir, edges[e].present, start, reference);
        }

        NearestPoint nearest = { };
        nearest.rcpW = ir.f32(0.0f);

        auto atReference = scaledWeightsAt(ir, reference);

        for (uint32_t v = 0u; v < 3u; v++) {
          nearest.weights[v] = ir.fmul(atReference[v], m_scale[v]);
          nearest.rcpW = ir.fadd(nearest.rcpW, nearest.weights[v]);
        }

        for (uint32_t v = 0u; v < 3u; v++)
          nearest.weights[v] = ir.fdiv(nearest.weights[v], nearest.rcpW);

        // The polygon runs the oriented way round, as a strip zigzagging from
        // its first point; walked backwards for a flipped triangle.
        for (uint32_t k = 0u; k < ClippedOutlinePoints; k++) {
          auto block = ir.beginIf(ir.ult(ir.u32(k), polygon.count));

          uint32_t step = (k + 1u) / 2u;
          auto fromStart = ir.u32(step);
          auto fromEnd = ir.isub(D3D11TirIr::U(), polygon.count, ir.u32(step));

          auto index = k == 0u ? ir.u32(0u)
            : (k & 1u) ? ir.select(D3D11TirIr::U(), flip, fromEnd, fromStart)
                       : ir.select(D3D11TirIr::U(), flip, fromStart, fromEnd);

          auto point = polygon.points[0u];

          for (uint32_t i = 1u; i < polygon.points.size(); i++)
            point = choose(ir, ir.ieq(index, ir.u32(i)), polygon.points[i], point);

          point = D3D11TirPoint { ir.fround(point.x), ir.fround(point.y) };

          auto scaled = scaledWeightsAt(ir, point);

          std::array<ir::SsaDef, 3u> screen = { };
          std::array<ir::SsaDef, 3u> perspective = { };

          for (uint32_t v = 0u; v < 3u; v++) {
            screen[v] = ir.fmul(scaled[v], m_scaled[v].w);
            perspective[v] = ir.fmul(scaled[v], m_scale[v]);
          }

          emitPoint(ir, outputs, screen, computePlaneWeights(ir, perspective, nearest), data);
          ir.endIf(block);
        }

        builder.add(ir::Op::EmitPrimitive(0u));
      }

      /**
       * \brief Cuts a convex polygon in subpixels at an edge pushed out
       *
       * Keeps what lies within the margin to the edge's left, one
       * Sutherland-Hodgman step, the kept points packed in order into one
       * slot more than came in. An edge outside the guard band keeps all.
       */
      D3D11TirPolygon cutPolygon(D3D11TirIr& ir, const D3D11TirPolygon& polygon, const D3D11TirEdge& edge) {
        auto sx = ir.itof(edge.start.x);
        auto sy = ir.itof(edge.start.y);
        auto dx = ir.itof(ir.isub(D3D11TirIr::I(), edge.end.x, edge.start.x));
        auto dy = ir.itof(ir.isub(D3D11TirIr::I(), edge.end.y, edge.start.y));
        auto margin = ir.fmul(ir.f32(m_dilation), ir.fadd(ir.fabs(dx), ir.fabs(dy)));

        auto distance = [&] (const D3D11TirPoint& p) {
          return ir.fadd(ir.fsub(
            ir.fmul(dx, ir.fsub(p.y, sy)),
            ir.fmul(dy, ir.fsub(p.x, sx))), margin);
        };

        uint32_t slots = uint32_t(polygon.points.size());

        std::vector<D3D11TirPoint> candidates;
        std::vector<ir::SsaDef> kept;

        for (uint32_t i = 0u; i < slots; i++) {
          auto inRange = ir.ult(ir.u32(i), polygon.count);

          const auto& current = polygon.points[i];
          auto next = polygon.points[0u];

          if (i + 1u < slots)
            next = choose(ir, ir.ult(ir.u32(i + 1u), polygon.count), polygon.points[i + 1u], next);

          auto dc = distance(current);
          auto dn = distance(next);

          auto currentIn = ir.fge(dc, ir.f32(0.0f));
          auto nextIn = ir.fge(dn, ir.f32(0.0f));
          auto t = ir.fdiv(dc, ir.fsub(dc, dn));

          candidates.push_back(current);
          kept.push_back(ir.band(inRange, currentIn));

          candidates.push_back(D3D11TirPoint {
            ir.fadd(current.x, ir.fmul(t, ir.fsub(next.x, current.x))),
            ir.fadd(current.y, ir.fmul(t, ir.fsub(next.y, current.y))) });
          kept.push_back(ir.band(inRange, ir.bor(
            ir.band(currentIn, ir.bnot(nextIn)),
            ir.band(ir.bnot(currentIn), nextIn))));
        }

        D3D11TirPolygon result = { };
        result.points.resize(slots + 1u, D3D11TirPoint { ir.f32(0.0f), ir.f32(0.0f) });

        auto prefix = ir.u32(0u);

        for (uint32_t j = 0u; j < candidates.size(); j++) {
          for (uint32_t k = 0u; k <= std::min(j, slots); k++) {
            auto here = ir.band(kept[j], ir.ieq(prefix, ir.u32(k)));
            result.points[k] = choose(ir, here, candidates[j], result.points[k]);
          }

          prefix = ir.iadd(D3D11TirIr::U(), prefix, ir.select(D3D11TirIr::U(), kept[j], ir.u32(1u), ir.u32(0u)));
        }

        result.count = ir.umin(prefix, ir.u32(slots + 1u));
        return result;
      }

    };


    /**
     * \brief Pixel shader computing the forced pattern's coverage
     *
     * The application's pixel shader, with SV_Coverage computed from the
     * triangle the geometry shader hands it, and demoted where no sample
     * of the pattern is covered. A sample is covered if the edge function
     * of each of the triangle's edges is positive there, or zero on a top
     * or left edge, and if no plane is negative there: no clip distance
     * interpolated to it, nor its depth outside [0, 1] where D3D clips
     * depth. A clipped triangle hands over the edges it keeps in the guard
     * band and its planes in window space, which decide its samples as the
     * edges and planes of any other triangle do.
     */
    class D3D11TirPixelShaderConverter : public DxvkIrShaderConverter {

    public:

      D3D11TirPixelShaderConverter(
              std::string                   name,
              Rc<DxvkIrShaderConverter>     base,
              UINT                          sampleCount,
        const D3D11TirLayout&               layout)
      : m_name(std::move(name)), m_base(std::move(base)),
        m_sampleCount(sampleCount), m_layout(layout) { }

      void convertShader(ir::Builder& builder) {
        m_base->convertShader(builder);

        D3D11TirIr ir(builder);

        auto [entry, mainFunc] = findEntryPoint(builder);

        auto position = findInputBuiltIn(builder, ir::BuiltIn::ePosition);

        if (!position) {
          position = builder.add(ir::Op::DclInputBuiltIn(ir::Type(ir::ScalarType::eF32, 4u),
            entry, ir::BuiltIn::ePosition, ir::InterpolationModes(ir::InterpolationMode::eNoPerspective)));
        }

        std::vector<ir::SsaDef> dataIn;

        for (uint32_t i = m_layout.location; i < m_layout.distanceLocation(); i++) {
          auto data = builder.add(ir::Op::DclInput(ir::Type(ir::ScalarType::eU32, 4u),
            entry, i, 0u, ir::InterpolationModes(ir::InterpolationMode::eFlat)));
          builder.add(ir::Op::DebugName(data, "tir_coverage"));
          dataIn.push_back(data);
        }

        auto cursor = builder.setCursor(mainFunc);

        auto mask = computeCoverage(ir, position, dataIn);

        auto block = ir.beginIf(ir.ieq(mask, ir.u32(0u)));
        builder.add(ir::Op::Demote());
        ir.endIf(block);

        builder.setCursor(cursor);

        replaceCoverageInput(builder, mask);
        lowerSampleInterpolation(ir);
        rewriteDistances(ir, entry);
      }

      uint32_t determineResourceIndex(
              ir::ShaderStage           stage,
              ir::ScalarType            type,
              uint32_t                  regSpace,
              uint32_t                  regIndex) const {
        return m_base->determineResourceIndex(stage, type, regSpace, regIndex);
      }

      void dumpSource(const std::string& path) const {
        m_base->dumpSource(path);
      }

      std::string getDebugName() const {
        return m_name;
      }

    private:

      std::string                 m_name;
      Rc<DxvkIrShaderConverter>   m_base;
      UINT                        m_sampleCount;
      D3D11TirLayout              m_layout;

      ir::SsaDef computeCoverage(
              D3D11TirIr&                 ir,
              ir::SsaDef                  position,
        const std::vector<ir::SsaDef>&    dataIn) {
        auto& builder = ir.b();

        // Pixel center in fixed point. Fragment coordinates are exact
        // half-integers, so this conversion is exact as well.
        D3D11TirPoint center = { };
        center.x = ir.ftoi(ir.fmul(builder.add(ir::Op::InputLoad(D3D11TirIr::F(), position, ir.u32(0u))), ir.f32(SubpixelScale)));
        center.y = ir.ftoi(ir.fmul(builder.add(ir::Op::InputLoad(D3D11TirIr::F(), position, ir.u32(1u))), ir.f32(SubpixelScale)));

        std::vector<ir::SsaDef> data;

        for (uint32_t i = 0u; i < m_layout.dataWords(); i++)
          data.push_back(builder.add(ir::Op::InputLoad(D3D11TirIr::U(), dataIn[i / 4u], ir.u32(i % 4u))));

        auto flags = data[D3D11TirLayout::EdgeWords - 1u];
        auto valid = ir.ine(ir.iand(flags, ir.u32(FlagValid)), ir.u32(0u));

        // Edge functions at the pixel center, exact in 64 bits,
        // and their steps per subpixel
        struct Edge {
          ir::SsaDef value;
          ir::SsaDef dx;
          ir::SsaDef dy;
          ir::SsaDef bias;
        };

        std::array<Edge, 3u> edges = { };

        for (uint32_t e = 0u; e < 3u; e++) {
          D3D11TirPoint a = { ir.bitcast(D3D11TirIr::I(), data[4u * e + 0u]), ir.bitcast(D3D11TirIr::I(), data[4u * e + 1u]) };
          D3D11TirPoint b = { ir.bitcast(D3D11TirIr::I(), data[4u * e + 2u]), ir.bitcast(D3D11TirIr::I(), data[4u * e + 3u]) };

          auto dx = ir.widen(ir.isub(D3D11TirIr::I(), b.x, a.x));
          auto dy = ir.widen(ir.isub(D3D11TirIr::I(), b.y, a.y));

          auto rx = ir.widen(ir.isub(D3D11TirIr::I(), center.x, a.x));
          auto ry = ir.widen(ir.isub(D3D11TirIr::I(), center.y, a.y));

          edges[e].value = ir.isub(D3D11TirIr::L(),
            ir.imul(D3D11TirIr::L(), dx, ry),
            ir.imul(D3D11TirIr::L(), dy, rx));
          edges[e].dx = dx;
          edges[e].dy = dy;

          auto topLeft = ir.ine(ir.iand(flags, ir.u32(1u << (FlagTopLeftShift + e))), ir.u32(0u));
          edges[e].bias = ir.select(D3D11TirIr::L(), topLeft, ir.i64(0), ir.i64(1));
        }

        std::vector<std::array<ir::SsaDef, 3u>> planes(m_layout.clipPlanes + uint32_t(m_layout.depthClip));

        for (uint32_t p = 0u; p < planes.size(); p++) {
          for (uint32_t e = 0u; e < 3u; e++)
            planes[p][e] = ir.bitcast(D3D11TirIr::F(), data[D3D11TirLayout::EdgeWords + 3u * p + e]);
        }

        auto [pattern, count] = GetSamplePattern(m_sampleCount);
        auto mask = ir.u32(0u);

        for (uint32_t s = 0u; s < count; s++) {
          int32_t offsetX = pattern[s].x * int32_t(1u << (SubpixelBits - 4u));
          int32_t offsetY = pattern[s].y * int32_t(1u << (SubpixelBits - 4u));

          auto ox = ir.i64(offsetX);
          auto oy = ir.i64(offsetY);

          auto covered = ir.bconst(true);
          std::array<ir::SsaDef, 3u> weights = { };

          for (uint32_t e = 0u; e < 3u; e++) {
            auto value = ir.iadd(D3D11TirIr::L(), edges[e].value, ir.isub(D3D11TirIr::L(),
              ir.imul(D3D11TirIr::L(), edges[e].dx, oy),
              ir.imul(D3D11TirIr::L(), edges[e].dy, ox)));

            covered = ir.band(covered, ir.sge(ir.isub(D3D11TirIr::L(), value, edges[e].bias), ir.i64(0)));
            weights[e] = ir.itof(value);
          }

          // The sample in window coordinates, in subpixels, exact in floats
          D3D11TirPoint sample = {
            ir.itof(ir.iadd(D3D11TirIr::I(), center.x, ir.i32(offsetX))),
            ir.itof(ir.iadd(D3D11TirIr::I(), center.y, ir.i32(offsetY))) };

          for (uint32_t p = 0u; p < m_layout.clipPlanes; p++)
            covered = ir.band(covered, ir.fge(evaluatePlane(ir, planes[p], valid, weights, sample, false), ir.f32(0.0f)));

          if (m_layout.depthClip) {
            const auto& depth = planes[m_layout.clipPlanes];

            covered = ir.band(covered, ir.band(
              ir.fge(evaluatePlane(ir, depth, valid, weights, sample, false), ir.f32(0.0f)),
              ir.fge(evaluatePlane(ir, depth, valid, weights, sample, true), ir.f32(0.0f))));
          }

          mask = ir.ior(mask, ir.select(D3D11TirIr::U(), covered, ir.u32(1u << s), ir.u32(0u)));
        }

        return mask;
      }

      /**
       * \brief A plane's value at a sample, up to a positive factor
       *
       * For a triangle in fixed point the plane is its value at the vertex
       * opposite each edge, over w, weighted by the edge functions, which
       * are the sample's screen-space barycentrics times twice the area.
       * For a clipped triangle it is a function of window coordinates.
       * The complement is one minus the plane, which depth is held under.
       */
      static ir::SsaDef evaluatePlane(
              D3D11TirIr&                 ir,
        const std::array<ir::SsaDef, 3u>& plane,
              ir::SsaDef                  valid,
        const std::array<ir::SsaDef, 3u>& weights,
        const D3D11TirPoint&              sample,
              bool                        complement) {
        auto barycentric = ir.f32(0.0f);

        for (uint32_t e = 0u; e < 3u; e++) {
          auto value = complement ? ir.fsub(ir.f32(1.0f), plane[e]) : plane[e];
          barycentric = ir.fadd(barycentric, ir.fmul(weights[e], value));
        }

        auto window = ir.fadd(ir.fadd(
          ir.fmul(plane[0u], sample.x),
          ir.fmul(plane[1u], sample.y)), plane[2u]);

        if (complement)
          window = ir.fsub(ir.f32(1.0f), window);

        return ir.select(D3D11TirIr::F(), valid, barycentric, window);
      }

      void replaceCoverageInput(ir::Builder& builder, ir::SsaDef mask) {
        auto coverage = findInputBuiltIn(builder, ir::BuiltIn::eSampleMask);

        if (!coverage)
          return;

        small_vector<ir::SsaDef, 16u> uses;
        builder.getUses(coverage, uses);

        for (auto use : uses) {
          if (builder.getOp(use).getOpCode() == ir::OpCode::eInputLoad)
            builder.rewriteDef(use, mask);
        }
      }

      /**
       * \brief Interpolates at the forced pattern's samples
       *
       * Pull-model interpolation by sample index uses the forced pattern,
       * whose positions the pixel shader interpolates at as offsets from
       * the pixel center: the rasterizer runs at one sample.
       */
      void lowerSampleInterpolation(D3D11TirIr& ir) {
        auto& builder = ir.b();

        small_vector<ir::SsaDef, 16u> ops;

        for (auto iter = builder.getCode().first; iter != builder.getCode().second; iter++) {
          if (iter->getOpCode() == ir::OpCode::eInterpolateAtSample)
            ops.push_back(iter->getDef());
        }

        auto [pattern, count] = GetSamplePattern(m_sampleCount);

        for (auto def : ops) {
          auto op = builder.getOp(def);

          auto input = ir::SsaDef(op.getOperand(0u));
          auto address = ir::SsaDef(op.getOperand(1u));
          auto sample = ir::SsaDef(op.getOperand(2u));

          auto cursor = builder.setCursor(builder.getPrev(def));

          ir::SsaDef x = ir.f32(float(pattern[0u].x) / 16.0f);
          ir::SsaDef y = ir.f32(float(pattern[0u].y) / 16.0f);

          for (uint32_t s = 1u; s < count; s++) {
            auto match = ir.ieq(sample, ir.u32(s));
            x = ir.select(D3D11TirIr::F(), match, ir.f32(float(pattern[s].x) / 16.0f), x);
            y = ir.select(D3D11TirIr::F(), match, ir.f32(float(pattern[s].y) / 16.0f), y);
          }

          auto offset = builder.add(ir::Op::CompositeConstruct(ir::Type(ir::ScalarType::eF32, 2u), x, y));
          builder.setCursor(cursor);

          builder.rewriteOp(def, ir::Op::InterpolateAtOffset(op.getType(), input, address, offset));
        }
      }

      /**
       * \brief Reads clip and cull distances from ordinary inputs
       *
       * Where the geometry shader passes them as such, with the
       * interpolation the pixel shader declares for the clip distances.
       */
      void rewriteDistances(D3D11TirIr& ir, ir::SsaDef entry) {
        auto& builder = ir.b();

        if (!m_layout.distances)
          return;

        auto clip = findInputBuiltIn(builder, ir::BuiltIn::eClipDistance);
        auto cull = findInputBuiltIn(builder, ir::BuiltIn::eCullDistance);
        auto declaration = clip ? clip : cull;

        if (!declaration)
          return;

        const auto& op = builder.getOp(declaration);
        auto modes = ir::InterpolationModes(op.getOperand(op.getFirstLiteralOperandIndex() + 1u));

        std::vector<ir::SsaDef> inputs;

        for (uint32_t i = 0u; i < (m_layout.distances + 3u) / 4u; i++) {
          auto input = builder.add(ir::Op::DclInput(ir::Type(ir::ScalarType::eF32, 4u),
            entry, m_layout.distanceLocation() + i, 0u, modes));
          builder.add(ir::Op::DebugName(input, "tir_distances"));
          inputs.push_back(input);
        }

        if (clip)
          rewriteDistance(ir, clip, 0u, inputs);

        if (cull)
          rewriteDistance(ir, cull, m_layout.clipPlanes, inputs);
      }

      void rewriteDistance(
              D3D11TirIr&               ir,
              ir::SsaDef                declaration,
              uint32_t                  first,
        const std::vector<ir::SsaDef>&  inputs) {
        auto& builder = ir.b();

        uint32_t count = builder.getOp(declaration).getType().getArraySize(0u);

        small_vector<ir::SsaDef, 16u> uses;
        builder.getUses(declaration, uses);

        for (auto use : uses) {
          auto op = builder.getOp(use);

          if (!readsInput(op.getOpCode())) {
            builder.remove(use);
            continue;
          }

          auto address = ir::SsaDef(op.getOperand(1u));
          auto cursor = builder.setCursor(builder.getPrev(use));

          ir::SsaDef value;

          if (address && builder.getOp(address).isConstant()) {
            uint32_t index = uint32_t(builder.getOp(address).getOperand(0u));
            value = index < count ? readDistance(ir, op, first + index, inputs) : ir.f32(0.0f);
          } else {
            small_vector<ir::SsaDef, 8u> elements;

            for (uint32_t i = 0u; i < count; i++)
              elements.push_back(readDistance(ir, op, first + i, inputs));

            if (address) {
              value = ir.f32(0.0f);

              for (uint32_t i = 0u; i < count; i++)
                value = ir.select(D3D11TirIr::F(), ir.ieq(address, ir.u32(i)), elements[i], value);
            } else {
              ir::Op composite(ir::OpCode::eCompositeConstruct, op.getType());

              for (auto element : elements)
                composite.addOperand(element);

              value = builder.add(std::move(composite));
            }
          }

          builder.setCursor(cursor);
          builder.rewriteDef(use, value);
        }

        builder.remove(declaration);
      }

      ir::SsaDef readDistance(
              D3D11TirIr&               ir,
        const ir::Op&                   op,
              uint32_t                  index,
        const std::vector<ir::SsaDef>&  inputs) {
        if (index >= m_layout.distances)
          return ir.f32(0.0f);

        auto read = ir::Op(op)
          .setOperand(0u, inputs[index / 4u])
          .setOperand(1u, ir.u32(index % 4u));
        read.setType(D3D11TirIr::F());

        return ir.b().add(std::move(read));
      }

      static bool readsInput(ir::OpCode opCode) {
        return opCode == ir::OpCode::eInputLoad
            || opCode == ir::OpCode::eInterpolateAtCentroid
            || opCode == ir::OpCode::eInterpolateAtSample
            || opCode == ir::OpCode::eInterpolateAtOffset;
      }

      static ir::SsaDef findInputBuiltIn(ir::Builder& builder, ir::BuiltIn builtIn) {
        auto [a, b] = builder.getDeclarations();

        for (auto iter = a; iter != b; iter++) {
          if (iter->getOpCode() == ir::OpCode::eDclInputBuiltIn
           && ir::BuiltIn(iter->getOperand(iter->getFirstLiteralOperandIndex())) == builtIn)
            return iter->getDef();
        }

        return ir::SsaDef();
      }

      static std::pair<ir::SsaDef, ir::SsaDef> findEntryPoint(ir::Builder& builder) {
        auto [a, b] = builder.getDeclarations();

        for (auto iter = a; iter != b; iter++) {
          if (iter->getOpCode() == ir::OpCode::eEntryPoint)
            return std::make_pair(iter->getDef(), ir::SsaDef(iter->getOperand(0u)));
        }

        throw DxvkError("D3D11: TIR: Pixel shader has no entry point");
      }

    };

  }


  D3D11TirShaders::D3D11TirShaders(D3D11Device* pDevice)
  : m_device(pDevice) {
    auto dxvkDevice = pDevice->GetDXVKDevice();

    const auto& features = dxvkDevice->features();
    const auto& limits = dxvkDevice->properties().core.properties.limits;

    m_supported = features.core.features.geometryShader
               && features.core.features.shaderInt64;

    // Triangles are dilated by half a pixel and a margin of twice the
    // rasterizer's subpixel grid, a whole number of subpixels.
    uint32_t grid = uint32_t(SubpixelScale) >> std::min(limits.subPixelPrecisionBits, SubpixelBits);
    m_dilation = SubpixelScale / 2.0f + float(std::max(DilationMargin, 2u * grid));

    m_maxLocations = std::min(limits.maxFragmentInputComponents,
                              limits.maxGeometryOutputComponents) / 4u;
    m_maxGsComponents = limits.maxGeometryOutputComponents;
    m_maxGsTotalComponents = limits.maxGeometryTotalOutputComponents;
  }


  D3D11TirShaders::~D3D11TirShaders() {

  }


  D3D11TirGeometryShader D3D11TirShaders::GetGeometryShader(
    const Rc<DxvkShader>&         pPrevStage,
    const D3D11CommonShader*      pPixelShader,
          bool                    DepthClip) {
    std::lock_guard lock(m_mutex);

    GsKey key = { pPrevStage.ptr(),
      pPixelShader->GetInputRegisterCount(),
      pPixelShader->ReadsClipDistances(),
      DepthClip };

    key.interpolation = GetInterpolation(pPixelShader->GetShader());

    auto entry = m_geometryShaders.find(key);

    if (entry != m_geometryShaders.end())
      return entry->second.shader;

    GsEntry value = { pPrevStage, CreateGeometryShader(pPrevStage,
      key.location, key.forwardClip, key.depthClip, key.interpolation) };
    m_geometryShaders.insert({ key, value });
    return value.shader;
  }


  Rc<DxvkShader> D3D11TirShaders::GetPixelShader(
    const D3D11CommonShader*      pShader,
          UINT                    SampleCount,
    const D3D11TirLayout&         Layout) {
    std::lock_guard lock(m_mutex);

    auto base = pShader->GetShader();

    PsKey key = { base.ptr(), SampleCount, Layout };
    auto entry = m_pixelShaders.find(key);

    if (entry != m_pixelShaders.end())
      return entry->second.shader;

    auto name = str::format(base->debugName(), "_TIR", SampleCount, "_L", Layout.location, "_C", Layout.clipPlanes,
      Layout.depthClip ? "_Z" : "", Layout.distances ? str::format("_D", Layout.distances) : std::string());
    auto info = static_cast<DxvkIrShader*>(base.ptr())->getShaderCreateInfo();

    Rc<DxvkIrShaderConverter> converter = new D3D11TirPixelShaderConverter(
      name, pShader->GetConverter(), SampleCount, Layout);

    auto shader = m_device->GetDXVKDevice()->createCachedShader(name, info, converter);
    m_device->GetDXVKDevice()->registerShader(shader);

    m_pixelShaders.insert({ key, PsEntry { base, shader } });
    return shader;
  }


  D3D11TirInterpolation D3D11TirShaders::GetInterpolation(
    const Rc<DxvkShader>&         pPixelShader) {
    auto entry = m_interpolations.find(pPixelShader.ptr());

    if (entry != m_interpolations.end())
      return entry->second.interpolation;

    auto [data, size] = static_cast<DxvkIrShader*>(pPixelShader.ptr())->getSerializedIr();

    ir::Builder builder;
    ir::Deserializer deserializer(data, size);

    if (!deserializer.deserialize(builder))
      throw DxvkError("D3D11: TIR: Failed to deserialize shader");

    D3D11TirInterpolation interpolation;
    bool readsDistances = false;

    auto [a, b] = builder.getDeclarations();

    for (auto iter = a; iter != b; iter++) {
      uint32_t literal = iter->getFirstLiteralOperandIndex();

      if (iter->getOpCode() == ir::OpCode::eDclInput) {
        auto modes = ir::InterpolationModes(iter->getOperand(literal + 2u));
        const auto& type = iter->getType();

        uint32_t location = uint32_t(iter->getOperand(literal));
        uint32_t component = uint32_t(iter->getOperand(literal + 1u));
        uint32_t elements = type.isArrayType() ? type.getArraySize(0u) : 1u;
        uint32_t components = type.getBaseType(0u).getVectorSize();

        for (uint32_t e = 0u; e < elements; e++) {
          for (uint32_t c = 0u; c < components; c++) {
            interpolation.set(location + e, component + c,
              bool(modes & ir::InterpolationMode::eFlat),
              bool(modes & ir::InterpolationMode::eNoPerspective));
          }
        }
      }

      if (iter->getOpCode() == ir::OpCode::eDclInputBuiltIn) {
        auto builtIn = ir::BuiltIn(iter->getOperand(literal));

        if (builtIn != ir::BuiltIn::eClipDistance && builtIn != ir::BuiltIn::eCullDistance)
          continue;

        // Both are read with the clip distances' interpolation where the
        // pixel shader declares those, as its coverage variant reads them.
        if (builtIn == ir::BuiltIn::eClipDistance || !readsDistances) {
          auto modes = ir::InterpolationModes(iter->getOperand(literal + 1u));
          interpolation.distancesNoPerspective = bool(modes & ir::InterpolationMode::eNoPerspective);
        }

        readsDistances = true;
      }
    }

    m_interpolations.insert({ pPixelShader.ptr(), InterpolationEntry { pPixelShader, interpolation } });
    return interpolation;
  }


  D3D11TirGeometryShader D3D11TirShaders::CreateGeometryShader(
    const Rc<DxvkShader>&         pPrevStage,
          uint32_t                Location,
          bool                    ForwardClip,
          bool                    DepthClip,
    const D3D11TirInterpolation&  Interpolation) {
    D3D11TirGeometryShader result = { };
    result.layout.location = Location;
    result.layout.depthClip = DepthClip;

    auto [data, size] = static_cast<DxvkIrShader*>(pPrevStage.ptr())->getSerializedIr();

    ir::Builder builder;
    ir::Deserializer deserializer(data, size);

    if (!deserializer.deserialize(builder))
      throw DxvkError("D3D11: TIR: Failed to deserialize shader");

    std::vector<D3D11TirVarying> varyings;
    uint32_t components = 4u * Location + 1u;

    auto [a, b] = builder.getDeclarations();

    for (auto iter = a; iter != b; iter++) {
      if (iter->getOpCode() != ir::OpCode::eDclOutput
       && iter->getOpCode() != ir::OpCode::eDclOutputBuiltIn)
        continue;

      D3D11TirVarying varying = { };
      varying.type = iter->getType();
      varying.flags = iter->getFlags();

      uint32_t literal = iter->getFirstLiteralOperandIndex();

      if (iter->getOpCode() == ir::OpCode::eDclOutputBuiltIn) {
        varying.isBuiltIn = true;
        varying.builtIn = ir::BuiltIn(iter->getOperand(literal));

        switch (varying.builtIn) {
          case ir::BuiltIn::ePosition:
            components += 4u;
            break;

          case ir::BuiltIn::eClipDistance:
            result.layout.clipPlanes = varying.type.getArraySize(0u);
            [[fallthrough]];

          case ir::BuiltIn::eCullDistance:
            if (ForwardClip)
              result.layout.distances += varying.type.getArraySize(0u);
            break;

          default:
            // The layer and viewport index cannot be read by a geometry
            // shader, and the viewport index would need every viewport.
            Logger::warn(str::format("D3D11: TIR: ", pPrevStage->debugName(),
              " writes built-in ", uint32_t(varying.builtIn), ", not emulating TIR"));
            return result;
        }
      } else {
        varying.location = uint32_t(iter->getOperand(literal));
        varying.component = uint32_t(iter->getOperand(literal + 1u));
      }

      varyings.push_back(varying);
    }

    components += 4u * result.layout.locationCount();

    uint32_t vertices = uint32_t(DilatedStrip.size());

    if (Location + result.layout.locationCount() > m_maxLocations
     || components > m_maxGsComponents
     || components * vertices > m_maxGsTotalComponents) {
      Logger::warn(str::format("D3D11: TIR: ", pPrevStage->debugName(),
        " leaves no room for coverage data at location ", Location, ", not emulating TIR"));
      return result;
    }

    DxvkHashState interpolationHash;
    Interpolation.addHash(interpolationHash);

    auto name = str::format(pPrevStage->debugName(), "_TIRGS_L", Location, ForwardClip ? "_CLIP" : "", DepthClip ? "_Z" : "",
      "_DIL", std::hex, size_t(interpolationHash));

    DxvkIrShaderCreateInfo info = { };
    info.options = m_device->GetShaderOptions();

    Rc<DxvkIrShaderConverter> converter = new D3D11TirGeometryShaderConverter(
      name, std::move(varyings), result.layout, ForwardClip, m_dilation, Interpolation);

    result.shader = m_device->GetDXVKDevice()->createCachedShader(name, info, converter);
    m_device->GetDXVKDevice()->registerShader(result.shader);
    return result;
  }

}
