# The planes of a video frame as LINEAR images

In a Linux guest, from this directory:

```sh
cc -std=c11 -D_GNU_SOURCE -O2 -Wall -Wextra video_planes.c -lvulkan -o /tmp/video_planes
/tmp/video_planes
```

`list` or `dma-buf` as the argument runs that part alone.

It needs a C compiler, Vulkan 1.2 headers and loader and the kernel's DRM
headers, no display. It takes the first Vulkan device; set `VK_DRIVER_FILES`
to an ICD manifest to choose one.

For R8, RG8, R16 and RG16, each 250 by 62 pixels:

- The LINEAR modifier is offered, with a dma-buf in the query and without.
- An image made from a list of modifiers gets ordinary memory. A picture
  copied in comes out the same, and lies in the memory with the rows
  `vkGetImageSubresourceLayout` tells. The same with a layout of the caller's.
  Memory that ends before the image does is refused, and so is memory to be
  exported where the query says that such an image does not go out.
- An image with a layout of its writer's lies in the middle of a dma-buf of
  the guest's kernel driver. It is read and written in place, and no byte
  beside it changes. One that would end past the buffer is refused.
- A layout with rows shorter than the picture is refused.

The refusals are of calls the Vulkan specification forbids, so run it without
the validation layers.

Exit 0 means that all of it passed, 77 that the driver has no such images (the
kernel driver has to have `PVG_FEATURE_BO_MEMORY`) or that there is no pvg
device for the dma-buf part, 1 a failure.
