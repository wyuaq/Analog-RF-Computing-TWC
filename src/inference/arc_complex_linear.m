function z = arc_complex_linear(a,w,ell)
%ARC_COMPLEX_LINEAR Compute W^(ell)*x before adding noise or bias.
% Here a stores the packed input and w{ell} holds the Table I weights.
% For convolution, SSCB means height, width, channel and batch. dlconv
% applies the same M-by-N matrix at all P spatial positions implicitly.
% For the first dense layer, 5-by-5-by-32 becomes 800 rows per image
% (400 complex inputs). Subsequent matrices preserve the batch columns.

if ell <= 2
    z = extractdata(dlconv(dlarray(a,'SSCB'),w{ell},zeros(1,1,size(w{ell},4),'single')));
else
    if ell == 3, a = reshape(a,[],size(a,4)); end
    z = w{ell}*a;
end
end
