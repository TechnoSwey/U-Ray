import nn

value = [0.2, -0.4, 0.7, 1.1]
shift = [0.0, 0.3, 0.0, -0.2]
log_scale = [0.0, 0.6931471805599453, 0.0, -0.6931471805599453]
mask = [1, 0, 1, 0]

forward = nn.affine_coupling(value, shift, log_scale, mask)
inverse = nn.affine_coupling_inverse(forward[0], shift, log_scale, mask)
print("Flow transformed:", forward[0])
print("Flow log determinant:", forward[1])
print("Flow restored:", inverse[0])
