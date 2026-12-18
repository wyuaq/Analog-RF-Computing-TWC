function a = arc_encode_mnist(x)
%ARC_ENCODE_MNIST Map intensity p in [0,1] to p*exp(i*pi*p/2).
% The two channels hold the real and imaginary parts of the input.
% The 32-by-32 input yields 28-by-28 valid 5-by-5 windows in Table I.

p = single(x); phase = single(pi/2)*p;
a = cat(3,p.*cos(phase),p.*sin(phase));
if size(p,1) == 28
    padded = zeros(32,32,2,size(p,4),'single');
    padded(3:30,3:30,:,:) = a;
    a = padded;
end
end
