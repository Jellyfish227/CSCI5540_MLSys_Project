# Use the optional project-local TeX tree when available in the working copy.
use Cwd qw(abs_path);
if (-f '../.cache/texmf/tex/latex/acmart/acmart.cls') {
    $ENV{'TEXMFHOME'}  //= abs_path('../.cache/texmf');
    $ENV{'TEXMFVAR'}   //= abs_path('../.cache/texlive');
    $ENV{'TEXMFCONFIG'} //= abs_path('../.cache/texconfig');
}
