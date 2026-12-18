function power = estimate_layer_signal_powers(XTest,params,calIdx)
%ESTIMATE_LAYER_SIGNAL_POWERS Calibrate S_bar_ref^(ell) in Section III-A.
% Measure the clean MVM output before bias and activation in Table I order.

[w,b] = arc_pack_weights(params);
power = zeros(1,5);
for i = 1:100:numel(calIdx)
    idx = calIdx(i:min(i+99,end));
    a = arc_encode_mnist(XTest(:,:,:,idx));
    for ell = 1:5
        z = arc_complex_linear(a,w,ell);
        % z stacks real and imaginary parts. Twice the mean square gives
        % the mean power per complex entry. Weight by the batch size.
        power(ell) = power(ell) + numel(idx)*(2*mean(double(z(:)).^2));
        a = arc_complex_activate(z,b,ell);
    end
end
power = power/numel(calIdx);
end
