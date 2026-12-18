function layers = build_lenet_layer_table(metaNet)
%BUILD_LENET_LAYER_TABLE Map the five Table I layers to MVM dimensions.
% layers(ell).M, .N and .P correspond to M^(ell), N^(ell) and P^(ell).
% Convolution uses one input vector per window. Dense layers use P=1.

layers = repmat(struct('name','', 'M',[], 'N',[], 'P',[]), 5, 1);

% conv1
layers(1).name = 'conv1';
layers(1).M = metaNet.conv1.Cout;
layers(1).N = metaNet.conv1.k * metaNet.conv1.k * metaNet.conv1.Cin;
layers(1).P = prod(metaNet.conv1.outHW);

% conv2
layers(2).name = 'conv2';
layers(2).M = metaNet.conv2.Cout;
layers(2).N = metaNet.conv2.k * metaNet.conv2.k * metaNet.conv2.Cin;
layers(2).P = prod(metaNet.conv2.outHW);

% fc1
layers(3).name = 'fc1';
layers(3).M = metaNet.fc1.M;
layers(3).N = metaNet.fc1.N;
layers(3).P = 1;

% fc2
layers(4).name = 'fc2';
layers(4).M = metaNet.fc2.M;
layers(4).N = metaNet.fc2.N;
layers(4).P = 1;

% fc3
layers(5).name = 'fc3';
layers(5).M = metaNet.fc3.M;
layers(5).N = metaNet.fc3.N;
layers(5).P = 1;
end
