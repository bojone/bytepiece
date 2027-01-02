"""Build script for BytePiece and its C++17 extension.
Requires only a standard C++17 compiler (GCC, Clang, or MSVC) at build time.

Blogs:
- https://kexue.fm/archives/9752
"""

from pathlib import Path
import sys
from setuptools import setup, find_packages, Extension

if sys.platform == 'win32':
    extra_compile_args = ['/O2', '/std:c++17', '/EHsc', '/DNOMINMAX']
    extra_link_args = []
else:
    extra_compile_args = ['-O3', '-std=c++17', '-pthread', '-fno-math-errno', '-fno-trapping-math']
    extra_link_args = ['-pthread']

README = (Path(__file__).resolve().parent / 'README_en.md').read_text(encoding='utf-8')

setup(name='bytepiece',
      version='1.0.2',
      python_requires='>=3.8',
      description='Pure byte-based any-order minimum-entropy tokenizer',
      long_description=README,
      long_description_content_type='text/markdown',
      license='Apache License 2.0',
      url='https://github.com/bojone/bytepiece',
      project_urls={
          'Homepage': 'https://github.com/bojone/bytepiece',
          'Repository': 'https://github.com/bojone/bytepiece',
          'Documentation': 'https://github.com/bojone/bytepiece/blob/main/docs/guide_en.md',
          'Bug Tracker': 'https://github.com/bojone/bytepiece/issues',
      },
      author='bojone',
      author_email='bojone@spaces.ac.cn',
      classifiers=[
          'Development Status :: 5 - Production/Stable',
          'Intended Audience :: Developers',
          'Intended Audience :: Science/Research',
          'License :: OSI Approved :: Apache Software License',
          'Programming Language :: C++',
          'Programming Language :: Python :: 3',
          'Topic :: Scientific/Engineering :: Artificial Intelligence',
          'Topic :: Text Processing :: Linguistic',
      ],
      install_requires=['numpy'],
      extras_require={'high-order': ['any-gram>=0.2.0']},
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
