// SiTU applies a soft clamp to both inputs before the gate and up product.
float situ_tanh(float x) {
    return 1.0f - 2.0f / (exp(2.0f*x) + 1.0f);
}

float situ(float a, float b, float alpha, float limit) {
    const float act = alpha * situ_tanh(a / alpha) / (1.0f + exp(-a));
    const float up  = limit > 0.0f ? limit * situ_tanh(b / limit) : b;
    return act * up;
}
