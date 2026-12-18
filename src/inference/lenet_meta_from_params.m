function metaNet = lenet_meta_from_params(~)
%LENET_META_FROM_PARAMS Return the fixed Table I architecture.
% No weights are needed to compute shapes. outHW gives the spatial size
% before pooling. After two pooling stages, 16 maps of size 5-by-5 give
% 400 complex inputs to fc1.

metaNet = struct();
metaNet.inputSize = [32 32 1];
metaNet.conv1.k = 5; metaNet.conv1.Cin = 1; metaNet.conv1.Cout = 6; metaNet.conv1.outHW = [28 28];
metaNet.conv2.k = 5; metaNet.conv2.Cin = 6; metaNet.conv2.Cout = 16; metaNet.conv2.outHW = [10 10];
metaNet.flattenN = 16*5*5;
metaNet.fc1.M = 120; metaNet.fc1.N = metaNet.flattenN;
metaNet.fc2.M = 84;  metaNet.fc2.N = 120;
metaNet.fc3.M = 10;  metaNet.fc3.N = 84;
end

