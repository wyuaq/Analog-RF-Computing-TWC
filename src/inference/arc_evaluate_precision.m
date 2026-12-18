function [accuracy,details] = arc_evaluate_precision(targets,mode,panel,appliedNmse,nTrials)
%ARC_EVALUATE_PRECISION Run the paired LeNet trials in Figs. 5(a) and 6-9.
% targets(s,ell) gives the root NMSE for setting s and Table I layer ell.
% Uniform rows repeat epsilon five times. Mixed rows use epsilon^(ell).
% Figs. 8-9 pass effective root NMSE values after the impairment model.
% For Fig. 7, appliedNmse(image,ell,s,trial) supplies the NMSE
% directly. Its values replace targets.^2 for noise generation.
%
% accuracy(s) is a fraction. details.correct and details.loss are arranged
% as settings by trials, with one correct count and mean loss per trial.

if nargin<4, appliedNmse=[]; end
if nargin<5
    if strcmp(mode,'quick')
        nTrials=10;
        if strcmp(panel,'fig89'), nTrials=20; end
    elseif strcmp(panel,'fig89'), nTrials=200;
    elseif strcmp(panel,'fig7'), nTrials=30;
    else, nTrials=50;
    end
end
validateattributes(targets,{'numeric'},{'real','finite','nonnegative','nonempty','ncols',5});
validateattributes(nTrials,{'numeric'},{'integer','positive','scalar'});
previousRng=rng; restoreRng=onCleanup(@()rng(previousRng));
context=arc_mnist_context(mode,panel); n=context.nEvaluation;
[w,b]=arc_pack_weights(context.params); ref=context.referencePower;
batch=context.batchSize; truth=context.YEval(:); ns=size(targets,1);
if ~isempty(appliedNmse)
    assert(isequal([size(appliedNmse,1) size(appliedNmse,2) size(appliedNmse,3) size(appliedNmse,4)], ...
        [n 5 ns nTrials]) && all(isfinite(appliedNmse(:))) && all(appliedNmse(:)>=0));
end

% The clean pass supplies the digital baseline. Save the first linear
% output before bias because it is shared across every setting and trial.
% Here a is a packed network tensor, distinct from the mixer gain a_k.
first=zeros(28,28,12,n,'single'); clean=zeros(n,1,'uint8');
for begin=1:batch:n
    ix=begin:min(begin+batch-1,n);
    a=arc_complex_linear(arc_encode_mnist(context.XEval(:,:,:,ix)),w,1);
    first(:,:,:,ix)=a;
    for ell=1:5
        if ell>1, a=arc_complex_linear(a,w,ell); end
        a=arc_complex_activate(a,b,ell);
    end
    [~,im]=max(a,[],1); clean(ix)=uint8(im-1);
end

% Pair settings by using the same standard-normal draws within a trial.
% Each subsequent layer takes the preceding noisy activation as its input.
correct=zeros(ns,nTrials); loss=zeros(ns,nTrials);
for rep=1:nTrials
    rng(500013+rep,'twister');
    for begin=1:batch:n
        ix=begin:min(begin+batch-1,n); nb=numel(ix);
        % Two real components per output give 12 and 32 conv channels,
        % followed by 240, 168 and 20 entries in the dense layers.
        noise={randn(28,28,12,nb,'single'),randn(10,10,32,nb,'single'), ...
               randn(240,nb,'single'),randn(168,nb,'single'),randn(20,nb,'single')};
        for s=1:ns
            a=first(:,:,:,ix);
            for ell=1:5
                if ell>1, a=arc_complex_linear(a,w,ell); end
                % Sec. III-A, (13)-(14): after equalization, the noise
                % power per complex entry is ref(ell)*NMSE_ref, where
                % ref(ell) is S_bar_ref^(ell). Split this power equally
                % across real and imaginary parts. scale is their std.
                if isempty(appliedNmse)
                    scale=single(targets(s,ell)*sqrt(ref(ell)/2));
                else
                    scale=sqrt(appliedNmse(ix,ell,s,rep)*single(ref(ell)/2));
                    if ell<=2, scale=reshape(scale,1,1,1,[]); else, scale=reshape(scale,1,[]); end
                end
                a=arc_complex_activate(a+noise{ell}.*scale,b,ell);
            end
            % MATLAB score rows 1:10 correspond to digits 0:9. A common
            % shift stabilizes cross-entropy. Here z holds shifted class
            % scores. The optimizer in Sec. V uses z for budget logits.
            [~,im]=max(a,[],1); y=truth(ix).'+1;
            correct(s,rep)=correct(s,rep)+nnz(im==y);
            z=double(a-max(a,[],1));
            loss(s,rep)=loss(s,rep)+sum(log(sum(exp(z),1))-z(sub2ind(size(z),y,1:nb)));
        end
    end
    fprintf('[%s] trial %d/%d\n',panel,rep,nTrials);
end
loss=loss/n;
accuracy=mean(correct,2)/n;
details=struct('digital',mean(double(clean)==truth),'referencePower',ref, ...
    'correct',correct,'loss',loss,'correctCount',sum(correct,2),'crossEntropy',mean(loss,2), ...
    'nImages',n,'nCalibration',context.nCalibration,'nTrials',nTrials, ...
    'trialSeeds',500013+(1:nTrials),'evaluationIndices',context.evaluationIndices, ...
    'calibrationIndices',context.calibrationIndices);
end
