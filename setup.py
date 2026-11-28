"""Build script for BytePiece and its C++17 extension.
Requires only a standard C++17 compiler (GCC, Clang, or MSVC) at build time, with no
Cython or pyahocorasick dependencies.

Blogs:
- https://kexue.fm/archives/9752
"""

import sys
from setuptools import setup, find_packages, Extension

extra_compile_args = ['-O3', '-std=c++17', '-pthread']
extra_link_args = ['-pthread']
if sys.platform == 'win32':
    extra_compile_args = ['/O2', '/std:c++17', '/EHsc']
    extra_link_args = []
elif sys.platform == 'darwin':
    extra_compile_args += ['-mmacosx-version-min=10.14']
    extra_link_args += ['-mmacosx-version-min=10.14', '-stdlib=libc++']

setup(name='bytepiece',
      version='0.8.0',
      python_requires='>=3.8',
      description='Smarter Byte-based Tokenizer',
      long_description=open('README_en.md', encoding='utf-8').read(),
      long_description_content_type='text/markdown',
      license='Apache License 2.0',
      url='https://github.com/bojone/bytepiece',
      author='bojone',
      author_email='bojone@spaces.ac.cn',
      install_requires=['numpy', 'tqdm'],
      packages=find_packages(),
      ext_modules=[
          Extension('bytepiece._core',
                    sources=['bytepiece/_core.cpp'],
                    language='c++',
                    extra_compile_args=extra_compile_args,
                    extra_link_args=extra_link_args)
      ],
      package_data={'bytepiece': ['*.cpp']},
      include_package_data=True)
