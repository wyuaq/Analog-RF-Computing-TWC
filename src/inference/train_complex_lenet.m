function train_complex_lenet(mnistDir,checkpoint,epochs,labels)
%TRAIN_COMPLEX_LENET Train the clean five-layer classifier in Table I.
% train_complex_lenet(mnistDir,checkpoint,epochs) reads the MNIST training
% split. With a fourth argument, supply raw 28-by-28-by-n images in place
% of mnistDir and n digit labels in 0:9. The default is five epochs.
% Save the completed model once so interrupted training can restart cleanly.
% Fig. 6 keeps this network fixed and trains only the precision variables.

if nargin<3,epochs=5;end
if nargin<4
    inputs=readIdx(fullfile(mnistDir,'train-images-idx3-ubyte'),16);
    labels=readIdx(fullfile(mnistDir,'train-labels-idx1-ubyte'),8);
else
    inputs=mnistDir;
end
labels=labels(:);
inputs=reshape(inputs,28,28,[]); n=numel(labels);
rng(1930,'twister');
% Convolution kernels use [height width Cin Cout]. Dense matrices use
% [M N]. For layer l, fan(l) = N^(l) and nOut(l) = M^(l). Each row of
% weights holds real weights, imaginary weights and the two bias halves.
shape={[5 5 1 6],[5 5 6 16],[120 400],[84 120],[10 84]};
fan=[25 150 400 120 84]; nOut=[6 16 120 84 10]; weights=cell(5,3);
for l=1:5
    scale=single(sqrt(3/fan(l)));
    for component=1:2,weights{l,component}=dlarray((2*rand(shape{l},'single')-1)*scale);end
    weights{l,3}=dlarray(zeros(2*nOut(l),1,'single'));
end
rng(1931,'twister'); ma=[];va=[];step=0;hist=zeros(epochs,2); eye10=single(eye(10));
for e=1:epochs
    order=randperm(n); lr=.0015*(.65^(e>=3))*(.6^(e>=5)); sumLoss=0; nCorrect=0;
    for j=1:128:n
        id=order(j:min(j+127,n)); nb=numel(id);
        % Match arc_encode_mnist, using raw pixel values in the IDX order.
        amplitude=single(inputs(:,:,id))/255; phase=amplitude*single(pi/2);
        a=zeros(32,32,2,nb,'single');
        a(3:30,3:30,1,:)=reshape(amplitude.*cos(phase),28,28,1,[]);a(3:30,3:30,2,:)=reshape(amplitude.*sin(phase),28,28,1,[]);
        target=eye10(:,double(labels(id))+1);
        [loss,derivative,score]=dlfeval(@batch,weights,dlarray(a,'SSCB'),target);
        step=step+1; [weights,ma,va]=adamupdate(weights,derivative,ma,va,step,lr);
        sumLoss=sumLoss+double(extractdata(loss))*nb;
        [~,im]=max(extractdata(score),[],1);nCorrect=nCorrect+nnz(im==double(labels(id)).'+1);
    end
    % Training metrics use one epoch's images. Test accuracy is computed
    % separately in arc_evaluate_precision on the chosen paper cohort.
    hist(e,:)=[sumLoss/n nCorrect/n];
    fprintf('Training LeNet, epoch %d/%d, loss %.5f, accuracy %.5f\n', ...
        e,epochs,hist(e,1),hist(e,2));
end

out=struct('history',hist,'epochs',epochs,'training_examples',n);
for l=1:5
    out.(sprintf('wr%d',l))=extractdata(weights{l,1});
    out.(sprintf('wi%d',l))=extractdata(weights{l,2});
    out.(sprintf('bias%d',l))=extractdata(weights{l,3});
end
save(checkpoint,'-struct','out');
end

function [loss,derivative,score]=batch(w,a,target)
% Build the real block form of W*x inside dlfeval so both weight parts
% receive gradients. Hidden activations follow arc_complex_activate.
for l=1:5
    r=w{l,1};q=w{l,2};b=w{l,3};
    if l<=2
        kernel=cat(4,cat(3,r,-q),cat(3,q,r));
        a=dlconv(a,kernel,reshape(b,1,1,[]));a=avgpool(relu(a),[2 2],'Stride',[2 2]);
    else
        if l==3,a=reshape(stripdims(a),[],size(target,2));end
        a=[r,-q;q,r]*a+b; if l<5,a=relu(a);end
    end
end
% Apply cross-entropy to the ten output magnitudes. Subtracting the
% largest score per image keeps the exponentials bounded.
score=sqrt(a(1:10,:).^2+a(11:20,:).^2+single(1e-12)); z=score-max(score,[],1);
loss=mean(log(sum(exp(z),1))-sum(target.*z,1)); derivative=dlgradient(loss,w);
end

function bytes=readIdx(path,header)
% Skip 16 header bytes for image data or 8 for digit labels.
f=fopen(path,'rb');assert(f>=0);finish=onCleanup(@()fclose(f));fseek(f,header,'bof');bytes=fread(f,inf,'*uint8');
end
