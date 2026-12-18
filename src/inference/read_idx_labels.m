function Y = read_idx_labels(path)
%READ_IDX_LABELS Read MNIST labels as an n-by-1 double vector in 0:9.
fid = fopen(path,'rb');
assert(fid>0, 'Cannot open %s', path);
cleanup = onCleanup(@()fclose(fid));
magic = fread(fid,1,'int32','ieee-be');
assert(isequal(magic,2049),'ARC:IDXFormat','Expected an IDX label file: %s',path);
num = fread(fid,1,'int32','ieee-be');
Y = fread(fid, num, 'uint8');
assert(numel(Y)==num,'ARC:IDXSize','Truncated IDX file: %s',path);
end

