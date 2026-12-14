; LIFT checked CPU tensor lowering; link crates/lift-export/runtime/cpu_runtime.c
; ABI: i32 function(input pointers..., output pointer), 0=success, 1=allocation failure
declare ptr @malloc(i64)
declare void @free(ptr)
declare void @llvm.memcpy.p0.p0.i64(ptr, ptr, i64, i1 immarg)
declare void @lift_rt_binary_f32(ptr, ptr, ptr, i64, i64, i32)
declare void @lift_rt_unary_f32(ptr, ptr, i64, i64, i32)
declare void @lift_rt_matmul_f32(ptr, ptr, ptr, i64, i64, i64)
declare void @lift_rt_binary_f64(ptr, ptr, ptr, i64, i64, i32)
declare void @lift_rt_unary_f64(ptr, ptr, i64, i64, i32)
declare void @lift_rt_matmul_f64(ptr, ptr, ptr, i64, i64, i64)

define i32 @forward(ptr %arg0, ptr %arg1, ptr %arg2, ptr %arg3, ptr %arg4, ptr %arg5, ptr %arg6, ptr %output) {
entry:
  %arena = call ptr @malloc(i64 18592)
  %oom = icmp eq ptr %arena, null
  br i1 %oom, label %failure, label %compute
failure:
  ret i32 1
compute:
  %r0 = getelementptr i8, ptr %arena, i64 0
  call void @lift_rt_matmul_f32(ptr %arg0, ptr %arg1, ptr %r0, i64 1, i64 512, i64 784)
  %r1 = getelementptr i8, ptr %arena, i64 2048
  call void @lift_rt_matmul_f32(ptr %arg0, ptr %arg1, ptr %r1, i64 1, i64 512, i64 784)
  %r2 = getelementptr i8, ptr %arena, i64 4096
  call void @lift_rt_binary_f32(ptr %r1, ptr %arg2, ptr %r2, i64 512, i64 512, i32 0)
  %r3 = getelementptr i8, ptr %arena, i64 6144
  call void @lift_rt_matmul_f32(ptr %arg0, ptr %arg1, ptr %r3, i64 1, i64 512, i64 784)
  %r4 = getelementptr i8, ptr %arena, i64 8192
  call void @lift_rt_binary_f32(ptr %r3, ptr %arg2, ptr %r4, i64 512, i64 512, i32 0)
  %r5 = getelementptr i8, ptr %arena, i64 10240
  call void @lift_rt_unary_f32(ptr %r4, ptr %r5, i64 512, i64 512, i32 0)
  %r6 = getelementptr i8, ptr %arena, i64 12288
  call void @lift_rt_matmul_f32(ptr %r5, ptr %arg3, ptr %r6, i64 1, i64 256, i64 512)
  %r7 = getelementptr i8, ptr %arena, i64 13312
  call void @lift_rt_matmul_f32(ptr %r5, ptr %arg3, ptr %r7, i64 1, i64 256, i64 512)
  %r8 = getelementptr i8, ptr %arena, i64 14336
  call void @lift_rt_binary_f32(ptr %r7, ptr %arg4, ptr %r8, i64 256, i64 256, i32 0)
  %r9 = getelementptr i8, ptr %arena, i64 15360
  call void @lift_rt_matmul_f32(ptr %r5, ptr %arg3, ptr %r9, i64 1, i64 256, i64 512)
  %r10 = getelementptr i8, ptr %arena, i64 16384
  call void @lift_rt_binary_f32(ptr %r9, ptr %arg4, ptr %r10, i64 256, i64 256, i32 0)
  %r11 = getelementptr i8, ptr %arena, i64 17408
  call void @lift_rt_unary_f32(ptr %r10, ptr %r11, i64 256, i64 256, i32 0)
  %r12 = getelementptr i8, ptr %arena, i64 18432
  call void @lift_rt_matmul_f32(ptr %r11, ptr %arg5, ptr %r12, i64 1, i64 10, i64 256)
  %r13 = getelementptr i8, ptr %arena, i64 18472
  call void @lift_rt_matmul_f32(ptr %r11, ptr %arg5, ptr %r13, i64 1, i64 10, i64 256)
  %r14 = getelementptr i8, ptr %arena, i64 18512
  call void @lift_rt_binary_f32(ptr %r13, ptr %arg6, ptr %r14, i64 10, i64 10, i32 0)
  %r15 = getelementptr i8, ptr %arena, i64 18552
  call void @lift_rt_unary_f32(ptr %r14, ptr %r15, i64 10, i64 10, i32 5)
  call void @llvm.memcpy.p0.p0.i64(ptr %output, ptr %r15, i64 40, i1 false)
  call void @free(ptr %arena)
  ret i32 0
}
