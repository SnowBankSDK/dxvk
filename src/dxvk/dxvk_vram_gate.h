#pragma once

#include <cstdint>

#include "dxvk_include.h"

namespace dxvk {

  /**
   * \brief What an allocation is for, as the embedder's gate is told
   *
   * Numbered as D3D12_MEMORY_POOL. Memory the host maps is
   * system memory, all other memory is video memory.
   */
  enum class DxvkVramPool : uint32_t {
    System = 1u,
    Video  = 2u,
  };

  /**
   * \brief Embedder's budget that an allocation is charged to
   *
   * The embedder's gate names the budget when memory is taken, and
   * the same value is passed back when that memory is given back.
   * \c None is a take the gate refused because it names no budget.
   */
  enum class DxvkVramBudget : uint32_t {
    Video = 0u,
    Host  = 1u,
    None  = 2u,
  };

  /**
   * \brief Embedder's video memory cap and host memory budget
   *
   * Mirrors the embedder's AvVramGate: a table of C callbacks that
   * hands out one account per device. Every allocation takes its size
   * from the account before the Vulkan call and gives it back when the
   * memory is freed. The embedder decides which budget an allocation
   * is charged to in \c takeAs, from the memory type and what the
   * memory is for, and the allocation is given back with \c giveTo
   * to the budget \c takeAs named.
   */
  struct DxvkVramGate {
    uint32_t size;
    void*    self;
    void*    (*open)(void* self, const uint8_t* gpuUuid);
    int      (*take)(void* account, uint64_t bytes);
    void     (*give)(void* account, uint64_t bytes);
    void     (*close)(void* self, void* account);
    uint64_t (*freeBytes)(void* account);
    uint64_t (*cap)(void* account);
    int      (*takeHost)(void* account, uint64_t bytes);
    void     (*giveHost)(void* account, uint64_t bytes);
    int      (*reliefWanted)(void* account);
    int      (*takeAs)(void* account, uint32_t memoryType, uint32_t pool, uint64_t bytes, uint32_t* budget);
    void     (*giveTo)(void* account, uint32_t budget, uint64_t bytes);
  };

  inline const DxvkVramGate* g_vramGate = nullptr;

  class DxvkVramAccount {

  public:

    DxvkVramAccount() = default;

    explicit DxvkVramAccount(const uint8_t* gpuUuid)
    : m_gate(g_vramGate) {
      if (!m_gate)
        return;

      if (m_gate->size < sizeof(DxvkVramGate)) {
        Logger::err(str::format("The embedder's memory gate table is ", m_gate->size,
          " bytes, this DXVK needs ", sizeof(DxvkVramGate),
          ": no memory is charged to the guest's video memory cap or the VM's host memory budget"));
        return;
      }

      m_account = m_gate->open(m_gate->self, gpuUuid);
    }

    DxvkVramAccount(const DxvkVramAccount&) = delete;
    DxvkVramAccount& operator = (const DxvkVramAccount&) = delete;

    DxvkVramAccount(DxvkVramAccount&& other) noexcept
    : m_gate(other.m_gate), m_account(other.m_account) {
      other.m_account = nullptr;
    }

    DxvkVramAccount& operator = (DxvkVramAccount&& other) noexcept {
      release();
      m_gate = other.m_gate;
      m_account = other.m_account;
      other.m_account = nullptr;
      return *this;
    }

    ~DxvkVramAccount() {
      release();
    }

    bool active() const {
      return m_account != nullptr;
    }

    /**
     * \brief Takes memory from the budget the embedder names
     *
     * \param [in] typeIndex Memory type index
     * \param [in] pool What the memory is for
     * \param [in] bytes Number of bytes to take
     * \param [out] budget Budget the bytes belong to. Written even
     *    if the bytes are not taken. Must be passed to \c giveTo.
     * \returns \c true if the bytes were taken
     */
    bool takeAs(
            uint32_t              typeIndex,
            DxvkVramPool          pool,
            VkDeviceSize          bytes,
            DxvkVramBudget&       budget) const {
      budget = DxvkVramBudget::Video;

      if (!m_account)
        return true;

      uint32_t answer = 0u;
      bool taken = m_gate->takeAs(m_account, typeIndex, uint32_t(pool), bytes, &answer);
      budget = answer <= uint32_t(DxvkVramBudget::Host) ? DxvkVramBudget(answer) : DxvkVramBudget::None;
      return taken;
    }

    /**
     * \brief Gives memory back to the budget it was taken from
     *
     * \param [in] budget Budget that \c takeAs named for the memory
     * \param [in] bytes Number of bytes to give back
     */
    void giveTo(DxvkVramBudget budget, VkDeviceSize bytes) const {
      if (m_account)
        m_gate->giveTo(m_account, uint32_t(budget), bytes);
    }

    bool reliefWanted() const {
      return m_account && m_gate->reliefWanted(m_account);
    }

  private:

    const DxvkVramGate* m_gate    = nullptr;
    void*               m_account = nullptr;

    void release() {
      if (m_account)
        m_gate->close(m_gate->self, m_account);

      m_account = nullptr;
    }

  };

}
