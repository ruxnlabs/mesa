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

static int
test_archive_pair(id<MTLDevice> device,
                  const char *mesh_a_path, const char *frag_a_path,
                  const char *mesh_b_path, const char *frag_b_path)
{
#if defined(__MAC_OS_X_VERSION_MAX_ALLOWED) && __MAC_OS_X_VERSION_MAX_ALLOWED >= 260000
   if (@available(macOS 26.0, *)) {
      if (![device supportsFamily:MTLGPUFamilyMetal4])
         return 77;

      id<MTLLibrary> ma = load_library(device, mesh_a_path);
      id<MTLLibrary> fa = load_library(device, frag_a_path);
      id<MTLLibrary> mb = load_library(device, mesh_b_path);
      id<MTLLibrary> fb = load_library(device, frag_b_path);

      for (int dir = 0; dir < 2; dir++) {
         id<MTLLibrary> m1 = dir == 0 ? ma : mb;
         id<MTLLibrary> f1 = dir == 0 ? fa : fb;
         id<MTLLibrary> m2 = dir == 0 ? mb : ma;
         id<MTLLibrary> f2 = dir == 0 ? fb : fa;

         MTL4PipelineDataSetSerializerDescriptor *sd =
            [MTL4PipelineDataSetSerializerDescriptor new];
         sd.configuration =
            MTL4PipelineDataSetSerializerConfigurationCaptureBinaries;
         id<MTL4PipelineDataSetSerializer> serializer =
            [device newPipelineDataSetSerializerWithDescriptor:sd];
         if (!serializer) {
            fprintf(stderr, "MTL4 serializer creation failed\n");
            return 1;
         }

         NSError *error = nil;
         MTL4CompilerDescriptor *ad = [MTL4CompilerDescriptor new];
         ad.pipelineDataSetSerializer = serializer;
         id<MTL4Compiler> archiver =
            [device newCompilerWithDescriptor:ad error:&error];
         if (!archiver) {
            fprintf(stderr, "MTL4 archiver creation failed: %s\n",
                    error ? error.localizedDescription.UTF8String : "unknown");
            return 1;
         }

         MTL4MeshRenderPipelineDescriptor *d1 =
            [MTL4MeshRenderPipelineDescriptor new];
         MTL4LibraryFunctionDescriptor *mf1 = [MTL4LibraryFunctionDescriptor new];
         mf1.library = m1;
         mf1.name = @"main0";
         d1.meshFunctionDescriptor = mf1;
         MTL4LibraryFunctionDescriptor *ff1 = [MTL4LibraryFunctionDescriptor new];
         ff1.library = f1;
         ff1.name = @"main0";
         d1.fragmentFunctionDescriptor = ff1;
         d1.colorAttachments[0].pixelFormat = MTLPixelFormatBGRA8Unorm;

         id<MTLRenderPipelineState> s1 =
            [archiver newRenderPipelineStateWithDescriptor:d1
                                       compilerTaskOptions:nil
                                                     error:&error];
         if (!s1) {
            fprintf(stderr, "MTL4 archive build dir=%d failed: %s\n", dir,
                    error ? error.localizedDescription.UTF8String : "unknown");
            return 1;
         }

         NSString *tmp = [NSTemporaryDirectory()
            stringByAppendingPathComponent:
               [NSString stringWithFormat:@"air-mesh-arch-%d-%d.mtl4archive",
                                          getpid(), dir]];
         NSURL *url = [NSURL fileURLWithPath:tmp];
         [[NSFileManager defaultManager] removeItemAtURL:url error:nil];
         if (![serializer serializeAsArchiveAndFlushToURL:url error:&error]) {
            fprintf(stderr, "MTL4 archive flush dir=%d failed: %s\n", dir,
                    error ? error.localizedDescription.UTF8String : "unknown");
            return 1;
         }

         id<MTL4Archive> archive = [device newArchiveWithURL:url error:&error];
         MTL4CompilerTaskOptions *opts = nil;
         if (archive) {
            opts = [MTL4CompilerTaskOptions new];
            opts.lookupArchives = @[archive];
         } else {
            [[NSFileManager defaultManager] removeItemAtURL:url error:nil];
            /* Under MTL_SHADER_VALIDATION=1 Metal tags serialized archives with
             * an incompatible deployment target on macOS 27; fall back to
             * direct compilation without lookupArchives in that mode. */
            const char *sv = getenv("MTL_SHADER_VALIDATION");
            if (!sv || strcmp(sv, "1") != 0) {
               fprintf(stderr, "MTL4 archive open dir=%d failed: %s\n", dir,
                       error ? error.localizedDescription.UTF8String : "unknown");
               return 1;
            }
         }

         MTL4CompilerDescriptor *cd = [MTL4CompilerDescriptor new];
         id<MTL4Compiler> compiler =
            [device newCompilerWithDescriptor:cd error:&error];
         if (!compiler) {
            [[NSFileManager defaultManager] removeItemAtURL:url error:nil];
            fprintf(stderr, "MTL4 compiler creation failed: %s\n",
                    error ? error.localizedDescription.UTF8String : "unknown");
            return 1;
         }

         MTL4MeshRenderPipelineDescriptor *d2 =
            [MTL4MeshRenderPipelineDescriptor new];
         MTL4LibraryFunctionDescriptor *mf2 = [MTL4LibraryFunctionDescriptor new];
         mf2.library = m2;
         mf2.name = @"main0";
         d2.meshFunctionDescriptor = mf2;
         MTL4LibraryFunctionDescriptor *ff2 = [MTL4LibraryFunctionDescriptor new];
         ff2.library = f2;
         ff2.name = @"main0";
         d2.fragmentFunctionDescriptor = ff2;
         d2.colorAttachments[0].pixelFormat = MTLPixelFormatBGRA8Unorm;

         id<MTLRenderPipelineState> s2 =
            [compiler newRenderPipelineStateWithDescriptor:d2
                                       compilerTaskOptions:opts
                                                     error:&error];
         [[NSFileManager defaultManager] removeItemAtURL:url error:nil];
         if (!s2) {
            fprintf(stderr, "MTL4 archive lookup dir=%d failed: %s (%s:%ld)\n",
                    dir,
                    error ? error.localizedDescription.UTF8String : "unknown",
                    error ? error.domain.UTF8String : "none",
                    error ? (long)error.code : 0L);
            return 1;
         }
      }
   }
#else
   (void)device;
   (void)mesh_a_path;
   (void)frag_a_path;
   (void)mesh_b_path;
   (void)frag_b_path;
   return 77;
#endif
   return 0;
}

int
main(int argc, char **argv)
{
   @autoreleasepool {
      if (argc == 6 && strcmp(argv[1], "--archive-pair") == 0) {
         id<MTLDevice> device = MTLCreateSystemDefaultDevice();
         if (!device) {
            fprintf(stderr, "No Metal device\n");
            return 77;
         }
         if (![device supportsFamily:MTLGPUFamilyApple7]) {
            fprintf(stderr, "Mesh shaders require Apple7+\n");
            return 77;
         }
         return test_archive_pair(device, argv[2], argv[3], argv[4], argv[5]);
      }
      if (argc != 4) {
         fprintf(stderr,
                 "usage: %s <task.metallib|-> <mesh.metallib> <frag.metallib>\n"
                 "       %s --archive-pair <meshA> <fragA> <meshB> <fragB>\n",
                 argv[0], argv[0]);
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
