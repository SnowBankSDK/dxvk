#pragma once

#include <array>
#include <unordered_map>
#include <vector>

#include "../dxvk/dxvk_shader_ir.h"

#include "../util/thread.h"

namespace dxvk {

  class D3D11CommonShader;
  class D3D11Device;

  /**
   * \brief Where the coverage data lives in the pixel shader's inputs
   *
   * The locations right after the pixel shader's own inputs, as words:
   * each of the triangle's three edges as its two ends in fixed point,
   * then the triangle's flags, then three words for each plane samples
   * are clipped at: each clip distance, then depth where D3D clips it.
   * Dilated geometry then hands a pixel shader that reads clip or cull
   * distances those distances as ordinary inputs, clip distances first:
   * as built-ins the rasterizer would clip and cull the dilated geometry.
   */
  struct D3D11TirLayout {
    /// Words of the edges and the flags
    static constexpr uint32_t EdgeWords = 13u;

    /// First input location the coverage data occupies
    uint32_t location = 0u;
    /// Clip distances evaluated per sample
    uint32_t clipPlanes = 0u;
    /// Whether depth is clipped per sample, as DepthClipEnable asks
    bool depthClip = false;
    /// Clip and cull distances passed as ordinary inputs
    uint32_t distances = 0u;

    /// Words of the coverage data
    uint32_t dataWords() const {
      return EdgeWords + 3u * (clipPlanes + uint32_t(depthClip));
    }

    /// First location of the distances passed as ordinary inputs
    uint32_t distanceLocation() const {
      return location + (dataWords() + 3u) / 4u;
    }

    /// Number of locations the coverage data occupies
    uint32_t locationCount() const {
      return distanceLocation() - location + (distances + 3u) / 4u;
    }

    bool eq(const D3D11TirLayout& other) const {
      return location == other.location
          && clipPlanes == other.clipPlanes
          && depthClip == other.depthClip
          && distances == other.distances;
    }
  };


  /**
   * \brief How the pixel shader interpolates its inputs
   *
   * One bit per component of each input location. Dilated geometry
   * extrapolates each input to the vertices it emits as the pixel
   * shader interpolates it: along the triangle's plane, in screen
   * space, or not at all.
   */
  struct D3D11TirInterpolation {
    static constexpr uint32_t MaxLocations = 32u;

    std::array<uint32_t, MaxLocations / 8u> flat = { };
    std::array<uint32_t, MaxLocations / 8u> noPerspective = { };
    /// Whether clip and cull distances are read without perspective
    bool distancesNoPerspective = false;

    void set(uint32_t location, uint32_t component, bool isFlat, bool isNoPerspective) {
      uint32_t bit = 4u * location + component;

      if (location >= MaxLocations || component >= 4u)
        return;

      flat[bit / 32u] |= uint32_t(isFlat) << (bit % 32u);
      noPerspective[bit / 32u] |= uint32_t(isNoPerspective) << (bit % 32u);
    }

    bool isFlat(uint32_t location, uint32_t component) const {
      uint32_t bit = 4u * location + component;
      return location < MaxLocations && component < 4u && (flat[bit / 32u] >> (bit % 32u)) & 1u;
    }

    bool isNoPerspective(uint32_t location, uint32_t component) const {
      uint32_t bit = 4u * location + component;
      return location < MaxLocations && component < 4u && (noPerspective[bit / 32u] >> (bit % 32u)) & 1u;
    }

    bool eq(const D3D11TirInterpolation& other) const {
      return flat == other.flat
          && noPerspective == other.noPerspective
          && distancesNoPerspective == other.distancesNoPerspective;
    }

    void addHash(DxvkHashState& hash) const {
      for (uint32_t i = 0u; i < flat.size(); i++) {
        hash.add(flat[i]);
        hash.add(noPerspective[i]);
      }

      hash.add(uint32_t(distancesNoPerspective));
    }
  };


  /**
   * \brief Output of the stage feeding the rasterizer
   *
   * One output declaration of the vertex or domain shader,
   * which the geometry shader reads and passes on.
   */
  struct D3D11TirVarying {
    dxbc_spv::ir::Type    type;
    dxbc_spv::ir::OpFlags flags;
    dxbc_spv::ir::BuiltIn builtIn = dxbc_spv::ir::BuiltIn::ePosition;
    bool                  isBuiltIn = false;
    uint32_t              location = 0u;
    uint32_t              component = 0u;
  };


  /**
   * \brief Geometry shader for one previous stage and layout
   */
  struct D3D11TirGeometryShader {
    /// The geometry shader, or null if the previous
    /// stage's outputs leave TIR unable to be emulated
    Rc<DxvkShader>  shader;
    /// Layout of the data handed to the pixel shader
    D3D11TirLayout  layout;
  };


  /**
   * \brief Shaders that emulate target-independent rasterization
   *
   * Target-independent rasterization (TIR, D3D11.1) rasterizes at a forced
   * sample count, up to 16, whatever the render targets are, which must be
   * single-sampled: the pixel shader runs once per pixel with any sample of
   * D3D's standard pattern covered, and sees that pattern's coverage as
   * SV_Coverage. Vulkan rasterizes at the attachments' sample count, and
   * only NVIDIA's mixed-samples extension decouples the two. Nor do all
   * GPUs rasterize 16 samples at all: RADV offers 8 at most.
   *
   * So it is emulated, the same on every GPU. The draw is rasterized at
   * one sample, and the geometry shader dilates each triangle so that every
   * pixel the triangle touches gets a fragment: it emits the triangle grown
   * by a square of a pixel's size, whose outline it walks as a strip, at
   * points it puts on the triangle's plane, with every input of the pixel
   * shader extrapolated there as the pixel shader interpolates it. Not
   * conservative rasterization: it hands a pixel a fragment for each
   * triangle touching it, and so two to a pixel on a line along which the
   * rasterizer splits a primitive it clips, or along which a clipped
   * triangle's outline is split into triangles, where D3D runs the pixel
   * shader once. A geometry shader hands each
   * fragment its triangle's edges in the rasterizer's own fixed point (16.8,
   * snapped round-to-nearest-even), clipped to a guard band first where a
   * vertex lies behind the eye or past it, as D3D's rasterizer clips, and
   * the pixel shader computes the forced pattern's coverage from them with
   * the top-left rule, exactly as a D3D rasterizer does, clipping at clip
   * distances and depth at every sample as D3D requires. A pixel with no
   * sample covered is demoted. Draws with no render target bound
   * (UAV-only rendering) are emulated as well, even where Vulkan could
   * rasterize the count without attachments: hardware clips at clip
   * distances geometrically, which moved an edge past a sample by a
   * fraction of a subpixel, where D3D clips each sample.
   *
   * Creates and caches the geometry shader for each stage feeding the
   * rasterizer and the coverage-computing variant of each pixel shader.
   * Thread-safe.
   */
  class D3D11TirShaders {

  public:

    D3D11TirShaders(D3D11Device* pDevice);

    ~D3D11TirShaders();

    /**
     * \brief Checks whether the device can emulate TIR
     *
     * Requires geometry shaders and 64-bit integers, which
     * the edge functions of the 16.8 fixed point need.
     */
    bool IsSupported() const {
      return m_supported;
    }

    /**
     * \brief Geometry shader for the stage feeding the rasterizer
     *
     * \param [in] pPrevStage Vertex or domain shader
     * \param [in] pPixelShader Pixel shader the geometry shader feeds
     * \param [in] DepthClip Whether the rasterizer state clips depth
     * \returns Geometry shader and layout. The shader is null if
     *    the previous stage writes the layer or viewport index, or if
     *    the data does not fit into the remaining locations.
     */
    D3D11TirGeometryShader GetGeometryShader(
      const Rc<DxvkShader>&         pPrevStage,
      const D3D11CommonShader*      pPixelShader,
            bool                    DepthClip);

    /**
     * \brief Coverage-computing variant of a pixel shader
     *
     * \param [in] pShader Pixel shader
     * \param [in] SampleCount Forced sample count
     * \param [in] Layout Layout of the coverage data
     * \returns Pixel shader variant
     */
    Rc<DxvkShader> GetPixelShader(
      const D3D11CommonShader*      pShader,
            UINT                    SampleCount,
      const D3D11TirLayout&         Layout);

  private:

    struct GsKey {
      DxvkShader*             prevStage;
      uint32_t                location;
      bool                    forwardClip;
      bool                    depthClip;
      D3D11TirInterpolation   interpolation;

      bool eq(const GsKey& other) const {
        return prevStage == other.prevStage
            && location == other.location
            && forwardClip == other.forwardClip
            && depthClip == other.depthClip
            && interpolation.eq(other.interpolation);
      }

      size_t hash() const {
        DxvkHashState hash;
        hash.add(reinterpret_cast<uintptr_t>(prevStage));
        hash.add(location);
        hash.add(uint32_t(forwardClip));
        hash.add(uint32_t(depthClip));
        interpolation.addHash(hash);
        return hash;
      }
    };

    struct GsEntry {
      Rc<DxvkShader>          prevStage;
      D3D11TirGeometryShader  shader;
    };

    struct PsKey {
      DxvkShader*     shader;
      UINT            sampleCount;
      D3D11TirLayout  layout;

      bool eq(const PsKey& other) const {
        return shader == other.shader
            && sampleCount == other.sampleCount
            && layout.eq(other.layout);
      }

      size_t hash() const {
        DxvkHashState hash;
        hash.add(reinterpret_cast<uintptr_t>(shader));
        hash.add(sampleCount);
        hash.add(layout.location);
        hash.add(layout.clipPlanes);
        hash.add(uint32_t(layout.depthClip));
        hash.add(layout.distances);
        return hash;
      }
    };

    struct PsEntry {
      Rc<DxvkShader>  base;
      Rc<DxvkShader>  shader;
    };

    struct InterpolationEntry {
      Rc<DxvkShader>          shader;
      D3D11TirInterpolation   interpolation;
    };

    D3D11Device*      m_device;
    bool              m_supported = false;
    float             m_dilation = 0.0f;
    uint32_t          m_maxLocations = 0u;
    uint32_t          m_maxGsComponents = 0u;
    uint32_t          m_maxGsTotalComponents = 0u;

    dxvk::mutex       m_mutex;

    std::unordered_map<GsKey, GsEntry, DxvkHash, DxvkEq> m_geometryShaders;
    std::unordered_map<PsKey, PsEntry, DxvkHash, DxvkEq> m_pixelShaders;
    std::unordered_map<DxvkShader*, InterpolationEntry> m_interpolations;

    D3D11TirGeometryShader CreateGeometryShader(
      const Rc<DxvkShader>&         pPrevStage,
            uint32_t                Location,
            bool                    ForwardClip,
            bool                    DepthClip,
      const D3D11TirInterpolation&  Interpolation);

    D3D11TirInterpolation GetInterpolation(
      const Rc<DxvkShader>&         pPixelShader);

  };

}
