
#include <memory_resource>
struct DeviceMemoryResource : std::pmr::memory_resource {
    void *do_allocate(size_t bytes, size_t alignment) override;
    void do_deallocate(void *p, size_t bytes, size_t alignment) override;

    bool do_is_equal(const std::pmr::memory_resource &other) const noexcept override;
};
