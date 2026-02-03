__global__ void linear_forward_kernel(const float* input,
                                      const float* weight,
                                      const float* bias,
                                      float* output,
                                      int batch_size,
                                      int input_size,
                                      int output_size) {
    int out_idx   = blockIdx.x * blockDim.x + threadIdx.x; // neuron index (column)
    int batch_idx = blockIdx.y;                             // sample index (row)
    if (batch_idx < batch_size && out_idx < output_size) {
        const float* x = input  + batch_idx * input_size;
        const float* w = weight + out_idx   * input_size;

        float sum = 0.0f;
        #pragma unroll 4
        for (int i = 0; i < input_size; ++i) {
            sum += x[i] * w[i];
        }
        sum += bias[out_idx];
        output[batch_idx * output_size + out_idx] = sum;
    }
}