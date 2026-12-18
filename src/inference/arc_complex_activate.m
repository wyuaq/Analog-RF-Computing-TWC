function a = arc_complex_activate(z,b,ell)
%ARC_COMPLEX_ACTIVATE Apply the digital operations after the MVM.
% z holds the packed real/imaginary outputs, including any added noise.
% After bias, hidden layers use separate ReLUs on both parts. The first
% two layers also average each 2-by-2 spatial window. The output layer
% forms ten magnitude scores from the two ten-row blocks.

a = z+b{ell};
if ell == 5
    a = sqrt(a(1:10,:).^2+a(11:20,:).^2+single(1e-12));
else
    a = max(a,0);
    if ell <= 2
        a = (a(1:2:end,1:2:end,:,:)+a(2:2:end,1:2:end,:,:)+ ...
             a(1:2:end,2:2:end,:,:)+a(2:2:end,2:2:end,:,:))*.25;
    end
end
end
