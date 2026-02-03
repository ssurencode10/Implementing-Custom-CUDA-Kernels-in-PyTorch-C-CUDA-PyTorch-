__global__ void relu_backward_kernel(const float* grad_output,
                                     const float* input,
                                     float* grad_input,
                                     int size) {
    int idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx < size) {
        // d/dx ReLU(x) = 1 if x > 0 else 0
        grad_input[idx] = (input[idx] > 0.0f) ? grad_output[idx] : 0.0f;
    }
}