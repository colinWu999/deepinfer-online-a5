// SPDX-License-Identifier: Apache-2.0
// Compiled with -fsyntax-only by serving.hccl_check. Use the active CANN headers.
#include <cstdint>
#include <type_traits>

#include <acl/acl.h>
#ifdef DEEPINFER_FLAT_HCCL_HEADER
#include <hccl.h>
#else
#include <hccl/hccl.h>
#endif

static_assert(sizeof(void *) == 8 && sizeof(int) == 4, "Expected the AArch64 LP64 ABI");
static_assert(sizeof(HcclRootInfo) == DEEPINFER_HCCL_ROOT_BYTES, "HcclRootInfo storage size mismatch");
static_assert(std::is_trivially_copyable_v<HcclRootInfo>, "HcclRootInfo cannot be serialized as raw bytes");
static_assert(HCCL_SUCCESS == 0 && sizeof(HcclResult) == sizeof(int), "HcclResult ABI mismatch");
static_assert(HCCL_DATA_TYPE_UINT8 == DEEPINFER_HCCL_UINT8 && sizeof(HcclDataType) == sizeof(int), "HcclDataType ABI mismatch");
static_assert(std::is_pointer_v<HcclComm> && sizeof(HcclComm) == sizeof(void *), "HcclComm must be a pointer");
static_assert(std::is_pointer_v<aclrtStream> && sizeof(aclrtStream) == sizeof(void *), "aclrtStream must be a pointer");

using Root = HcclResult (*)(HcclRootInfo *);
using Init = HcclResult (*)(uint32_t, const HcclRootInfo *, uint32_t, HcclComm *);
using Transfer = HcclResult (*)(void *, uint64_t, HcclDataType, uint32_t, HcclComm, aclrtStream);
using Destroy = HcclResult (*)(HcclComm);

static_assert(std::is_same_v<decltype(&HcclGetRootInfo), Root>, "HcclGetRootInfo signature mismatch");
static_assert(std::is_same_v<decltype(&HcclCommInitRootInfo), Init>, "HcclCommInitRootInfo signature mismatch");
static_assert(std::is_same_v<decltype(&HcclSend), Transfer>, "HcclSend signature mismatch");
static_assert(std::is_same_v<decltype(&HcclRecv), Transfer>, "HcclRecv signature mismatch");
static_assert(std::is_same_v<decltype(&HcclCommDestroy), Destroy>, "HcclCommDestroy signature mismatch");
