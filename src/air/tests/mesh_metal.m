// SPDX-License-Identifier: MIT

#import <Foundation/Foundation.h>
#import <Metal/Metal.h>

static id<MTLLibrary>
load_library(id<MTLDevice> device, const char *path)
{
   NSError *error = nil;
   NSData *file = [NSData dataWithContentsOfFile:@(path)];
   if (!file) {
      fprintf(stderr, "Cannot read %s\n", path);
      exit(1);
   }
   dispatch_data_t data = dispatch_data_create(file.bytes, file.length, NULL,
                                                DISPATCH_DATA_DESTRUCTOR_DEFAULT);
   id<MTLLibrary> library = [device newLibraryWithData:data error:&error];
   if (!library) {
      NSLog(@"%s %@", path, error);
      exit(1);
   }
   return library;
}

static id<MTLFunction>
load_function(id<MTLLibrary> library, const char *path)
{
   id<MTLFunction> fn = [library newFunctionWithName:@"main0"];
   if (!fn) {
      fprintf(stderr, "Cannot find main0 in %s\n", path);
      exit(1);
   }
   return fn;
}

int
main(int argc, char **argv)
{
   @autoreleasepool {
      if (argc != 4) {
         fprintf(stderr, "usage: %s <task.metallib|-> <mesh.metallib> <frag.metallib>\n",
                 argv[0]);
         return 2;
      }
      id<MTLDevice> device = MTLCreateSystemDefaultDevice();
      if (!device) {
         fprintf(stderr, "No Metal device\n");
         return 77;
      }
      if (![device supportsFamily:MTLGPUFamilyApple7]) {
         fprintf(stderr, "Mesh shaders require Apple7+\n");
         return 77;
      }

      id<MTLLibrary> task_lib = strcmp(argv[1], "-") ? load_library(device, argv[1]) : nil;
      id<MTLLibrary> mesh_lib = load_library(device, argv[2]);
      id<MTLLibrary> frag_lib = load_library(device, argv[3]);

      MTLMeshRenderPipelineDescriptor *desc = [MTLMeshRenderPipelineDescriptor new];
      if (task_lib) {
         desc.objectFunction = load_function(task_lib, argv[1]);
         desc.payloadMemoryLength = 16384;
      }
      desc.meshFunction = load_function(mesh_lib, argv[2]);
      desc.fragmentFunction = load_function(frag_lib, argv[3]);
      desc.colorAttachments[0].pixelFormat = MTLPixelFormatBGRA8Unorm;

      NSError *error = nil;
      id<MTLRenderPipelineState> state =
         [device newRenderPipelineStateWithMeshDescriptor:desc
                                                  options:MTLPipelineOptionNone
                                               reflection:nil
                                                    error:&error];
      if (!state) {
         fprintf(stderr, "MTL3 mesh pipeline failed: %s\n",
                 error ? error.localizedDescription.UTF8String : "unknown");
         return 1;
      }

#if defined(__MAC_OS_X_VERSION_MAX_ALLOWED) && __MAC_OS_X_VERSION_MAX_ALLOWED >= 260000
      if (@available(macOS 26.0, *)) {
         if ([device supportsFamily:MTLGPUFamilyMetal4]) {
            MTL4CompilerDescriptor *cd = [MTL4CompilerDescriptor new];
            id<MTL4Compiler> compiler = [device newCompilerWithDescriptor:cd error:&error];
            if (!compiler) {
               fprintf(stderr, "MTL4 compiler creation failed: %s\n",
                       error ? error.localizedDescription.UTF8String : "unknown");
               return 1;
            }
            MTL4MeshRenderPipelineDescriptor *d4 = [MTL4MeshRenderPipelineDescriptor new];
            if (task_lib) {
               MTL4LibraryFunctionDescriptor *of = [MTL4LibraryFunctionDescriptor new];
               of.library = task_lib;
               of.name = @"main0";
               d4.objectFunctionDescriptor = of;
               d4.payloadMemoryLength = 16384;
            }
            MTL4LibraryFunctionDescriptor *mf = [MTL4LibraryFunctionDescriptor new];
            mf.library = mesh_lib;
            mf.name = @"main0";
            d4.meshFunctionDescriptor = mf;
            MTL4LibraryFunctionDescriptor *ff = [MTL4LibraryFunctionDescriptor new];
            ff.library = frag_lib;
            ff.name = @"main0";
            d4.fragmentFunctionDescriptor = ff;
            d4.colorAttachments[0].pixelFormat = MTLPixelFormatBGRA8Unorm;

            id<MTLRenderPipelineState> state4 =
               [compiler newRenderPipelineStateWithDescriptor:d4
                                          compilerTaskOptions:nil
                                                        error:&error];
            if (!state4) {
               fprintf(stderr, "MTL4 mesh pipeline failed: %s\n",
                       error ? error.localizedDescription.UTF8String : "unknown");
               return 1;
            }
         }
      }
#endif
      return 0;
   }
}
