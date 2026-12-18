function [w,b] = arc_pack_weights(params)
%ARC_PACK_WEIGHTS Implement W^(ell)*x using paired real-valued tensors.
% Write W = r + i*q. For x stacked as [real(x); imag(x)], the real
% block matrix [r -q; q r] returns [real(W*x); imag(W*x)].
% w{ell} represents the NN matrix W^(ell). The BS beamformer is f.
% b{ell} stacks the real and imaginary parts of the layer bias.

names = {'conv1','conv2','fc1','fc2','fc3'};
w = cell(5,1); b = cell(5,1);
for ell = 1:5
    layer = params.(names{ell});
    r = real(layer.W); q = imag(layer.W);
    b{ell} = [real(layer.b(:)); imag(layer.b(:))];
    if ell <= 2
        % dlconv stores input channels on dimension 3 and output channels
        % on dimension 4, so the same two block rows become output filters.
        w{ell} = cat(4,cat(3,r,-q),cat(3,q,r));
        b{ell} = reshape(b{ell},1,1,[]);
    else
        w{ell} = [r,-q;q,r];
    end
end
end
