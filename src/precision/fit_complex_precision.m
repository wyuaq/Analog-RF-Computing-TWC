function mixed = fit_complex_precision(physical,mode)
%FIT_COMPLEX_PRECISION Fit the five root NMSE targets in Fig. 6.
% Eq. (36) uses one epsilon^(ell) for all clients in layer ell. Each row
% of mixed contains the five targets for one energy budget Gamma_0.
% generate_fig6_physical supplies costs_geomean and budgets in J/MAC.
%
% Only the unconstrained logits z^(ell) are trained. Each loss evaluation
% holds W^(ell) fixed and injects noise at the precision specified by z.

mode=validatestring(mode,{'quick','paper'});
previousRng=rng; restoreRng=onCleanup(@()rng(previousRng));
paths=arc_paths();
params=arc_load_model();
[w,b]=arc_pack_weights(params);

% Estimate S_bar_ref^(ell) on the calibration split shared by Figs. 5-6.
% Only training images contribute gradients for the logits.
context=arc_mnist_context(mode,'fig6',paths.mnist,params);
images=readIdx(fullfile(paths.mnist,'train-images-idx3-ubyte'),16);
labels=readIdx(fullfile(paths.mnist,'train-labels-idx1-ubyte'),8);
n=numel(labels); assert(numel(images)==784*n);
images=reshape(images,28,28,n);
% The fixed training subset specifies image IDs only, in 1-based IDX order.
train=readmatrix(fullfile(paths.data,'fig6_mnist_train_ids.csv')).';
epochs=12;
if strcmp(mode,'quick')
    train=train(1:1000);
    epochs=2;
end
pixels=reshape(single(images(:,:,train))/255,28,28,1,[]);
encoded=arc_encode_mnist(pixels);

% Precompute W^(1)*x once. Its bias and precision-dependent noise are
% added later, allowing the same clean output to serve every update.
first=zeros(28,28,12,numel(train),'single');
for k=1:128:numel(train)
 ix=k:min(k+127,numel(train));
 first(:,:,:,ix)=extractdata(dlconv(dlarray(encoded(:,:,:,ix),'SSCB'),w{1},zeros(1,1,12,'single')));
end
target=single(eye(10)); target=target(:,double(labels(train))+1);

% In (36), Gamma_0 is in joules. Here the counterparts of omega_ell and
% Gamma_0 are normalized by K times the MACs per image. Multiplying both
% by 1e15 expresses the constraint in fJ/MAC without changing epsilon.
% The coefficients are fitted from SCA energies over training drops.
cost=single(physical.costs_geomean(:)*1e15); budgets=single(physical.budgets(:)*1e15);
signal=single(sqrt(context.referencePower(:)/2));

% Carry the previous budget's z forward, resetting Adam's moments for
% each budget. Two copies of each image receive independent noise draws.
mixed=zeros(numel(budgets),5); z=dlarray(zeros(5,1,'single'));
for j=1:numel(budgets)
    rng(25000+j-1,'twister'); m=[]; v=[]; step=0;
    for e=1:epochs
        order=randperm(numel(train));
        for begin=1:128:numel(train)
            id=order(begin:min(begin+127,end)); id=[id id];
            [~,g]=dlfeval(@loss, z,budgets(j),cost,first(:,:,:,id),target(:,id),signal,w,b);
            % Clip each gradient component before the Adam step in (39).
            step=step+1; g=max(-50,min(50,g));
            [z,m,v]=adamupdate(z,g,m,v,step,.03);
        end
    end
    % Recover epsilon^(ell) = 1/sqrt(gamma^(ell)) for inference.
    gamma=profile(z,budgets(j),cost);
    mixed(j,:)=double(extractdata(gamma)).^(-.5);
    assert(sum(double(cost)./mixed(j,:)'.^2)<=double(budgets(j))*(1+2e-5));
    fprintf('Fitted precision budget %d/%d in MATLAB.\n',j,numel(budgets));
end
end

function [L,g]=loss(z,B,cost,first,labels,signal,w,b)
% L is mini-batch cross-entropy, the loss in (36). Here k indexes layers
% (ell in the paper). signal(k) = sqrt(S_bar_ref^(ell)/2), so stddev
% gives the noise scale for each real or imaginary component.
gamma=profile(z,B,cost);
stddev=signal./sqrt(gamma);
Y=dlarray(first,'SSCB');
for k=1:5
    if k==2
        Y=dlconv(Y,w{k},zeros(size(b{k}),'single'));
    elseif k>=3
        if k==3, Y=reshape(stripdims(Y),[],size(labels,2)); end
        Y=w{k}*Y;
    end
    noise=randn(size(Y),'single');
    Y=Y+stddev(k)*noise+b{k};
    if k<5,Y=relu(Y);end
    if k<3,Y=avgpool(Y,[2 2],'Stride',[2 2]);end
end
r=Y(1:10,:);q=Y(11:20,:);
scores=sqrt(r.^2+q.^2+single(1e-12));
a=scores-max(scores,[],1);
L=mean(log(sum(exp(a),1))-sum(labels.*a,1));
g=dlgradient(L,z);
end

function gamma=profile(z,B,cost)
% Eqs. (37)-(38): a/sum(a) gives the shares pi^(ell). B denotes the
% normalized budget Gamma_0 here. Reserve gamma_min = 0.001 per layer
% and divide each remaining share by its layer cost. The numerical cap
% of 2e4 can leave some budget unused if a precision reaches the cap.
a=exp(z-max(z));
gamma=min(single(2e4),single(.001)+(B-single(.001)*sum(cost))*(a/sum(a))./cost);
end

function bytes=readIdx(file,nheader)
% Read the raw training pixels or labels after the IDX header.
f=fopen(file,'rb'); assert(f>=0,'Cannot open %s',file);
finish=onCleanup(@()fclose(f)); fseek(f,nheader,'bof'); bytes=fread(f,inf,'uint8=>uint8');
end
