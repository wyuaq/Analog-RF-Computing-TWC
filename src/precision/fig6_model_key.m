function key = fig6_model_key(paths)
%FIG6_MODEL_KEY Match the offline targets to the classifier and training set.
% Changing the LeNet weights, training indices or hardware invalidates the fit.
hash = java.security.MessageDigest.getInstance('SHA-256');
fid = fopen(paths.model,'rb');
cleanup = onCleanup(@() fclose(fid));
hash.update(fread(fid,Inf,'*int8'));
ids = readmatrix(fullfile(paths.data,'fig6_mnist_train_ids.csv'));
hash.update(typecast(uint32(ids(:)),'int8'));
key = struct('digest',hash.digest(),'hardware',arc_default_hardware());
end
