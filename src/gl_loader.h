// gl_loader.h — minimal OpenGL 3.3 core loader (no glad dependency).
#pragma once

#include <cstddef>
#include <cstdint>

typedef unsigned int GLenum;
typedef unsigned char GLboolean;
typedef unsigned int GLbitfield;
typedef void GLvoid;
typedef char GLchar;
typedef int GLint;
typedef unsigned int GLuint;
typedef int GLsizei;
typedef float GLfloat;
typedef double GLdouble;
typedef std::ptrdiff_t GLintptr;
typedef std::ptrdiff_t GLsizeiptr;

#define GL_FALSE 0
#define GL_TRUE 1
#define GL_TRIANGLES 0x0004
#define GL_LINES 0x0001
#define GL_DEPTH_TEST 0x0B71
#define GL_BLEND 0x0BE2
#define GL_SRC_ALPHA 0x0302
#define GL_ONE_MINUS_SRC_ALPHA 0x0303
#define GL_COLOR_BUFFER_BIT 0x00004000
#define GL_DEPTH_BUFFER_BIT 0x00000100
#define GL_ARRAY_BUFFER 0x8892
#define GL_ELEMENT_ARRAY_BUFFER 0x8893
#define GL_TEXTURE_BUFFER 0x8C2A
#define GL_STREAM_DRAW 0x88E0
#define GL_STATIC_DRAW 0x88E4
#define GL_DYNAMIC_DRAW 0x88E8
#define GL_FLOAT 0x1406
#define GL_INT 0x1404
#define GL_UNSIGNED_INT 0x1405
#define GL_RGBA32F 0x8814
#define GL_TEXTURE0 0x84C0
#define GL_VERTEX_SHADER 0x8B31
#define GL_FRAGMENT_SHADER 0x8B30
#define GL_COMPILE_STATUS 0x8B81
#define GL_LINK_STATUS 0x8B82
#define GL_INFO_LOG_LENGTH 0x8B84
#define GL_CULL_FACE 0x0B44
#define GL_BACK 0x0405
#define GL_RGBA 0x1908
#define GL_UNSIGNED_BYTE 0x1401
#define GL_PACK_ALIGNMENT 0x0D05

#define GL_DECLARE(ret, name, args) \
    typedef ret (*PFN_##name) args; \
    extern PFN_##name name;

GL_DECLARE(void, glViewport, (GLint, GLint, GLsizei, GLsizei))
GL_DECLARE(void, glClearColor, (GLfloat, GLfloat, GLfloat, GLfloat))
GL_DECLARE(void, glClear, (GLbitfield))
GL_DECLARE(void, glEnable, (GLenum))
GL_DECLARE(void, glDisable, (GLenum))
GL_DECLARE(void, glBlendFunc, (GLenum, GLenum))
GL_DECLARE(void, glCullFace, (GLenum))
GL_DECLARE(void, glGenBuffers, (GLsizei, GLuint*))
GL_DECLARE(void, glBindBuffer, (GLenum, GLuint))
GL_DECLARE(void, glBufferData, (GLenum, GLsizeiptr, const GLvoid*, GLenum))
GL_DECLARE(void, glBufferSubData, (GLenum, GLintptr, GLsizeiptr, const GLvoid*))
GL_DECLARE(void, glDeleteBuffers, (GLsizei, const GLuint*))
GL_DECLARE(void, glGenVertexArrays, (GLsizei, GLuint*))
GL_DECLARE(void, glBindVertexArray, (GLuint))
GL_DECLARE(void, glDeleteVertexArrays, (GLsizei, const GLuint*))
GL_DECLARE(void, glVertexAttribPointer, (GLuint, GLint, GLenum, GLboolean, GLsizei, const GLvoid*))
GL_DECLARE(void, glVertexAttribIPointer, (GLuint, GLint, GLenum, GLsizei, const GLvoid*))
GL_DECLARE(void, glEnableVertexAttribArray, (GLuint))
GL_DECLARE(void, glDisableVertexAttribArray, (GLuint))
GL_DECLARE(void, glVertexAttribDivisor, (GLuint, GLuint))
GL_DECLARE(GLuint, glCreateShader, (GLenum))
GL_DECLARE(void, glShaderSource, (GLuint, GLsizei, const GLchar* const*, const GLint*))
GL_DECLARE(void, glCompileShader, (GLuint))
GL_DECLARE(void, glGetShaderiv, (GLuint, GLenum, GLint*))
GL_DECLARE(void, glGetShaderInfoLog, (GLuint, GLsizei, GLsizei*, GLchar*))
GL_DECLARE(void, glDeleteShader, (GLuint))
GL_DECLARE(GLuint, glCreateProgram, (void))
GL_DECLARE(void, glAttachShader, (GLuint, GLuint))
GL_DECLARE(void, glLinkProgram, (GLuint))
GL_DECLARE(void, glGetProgramiv, (GLuint, GLenum, GLint*))
GL_DECLARE(void, glGetProgramInfoLog, (GLuint, GLsizei, GLsizei*, GLchar*))
GL_DECLARE(void, glUseProgram, (GLuint))
GL_DECLARE(void, glDeleteProgram, (GLuint))
GL_DECLARE(GLint, glGetUniformLocation, (GLuint, const GLchar*))
GL_DECLARE(void, glUniform1i, (GLint, GLint))
GL_DECLARE(void, glUniform1f, (GLint, GLfloat))
GL_DECLARE(void, glUniform3f, (GLint, GLfloat, GLfloat, GLfloat))
GL_DECLARE(void, glUniformMatrix4fv, (GLint, GLsizei, GLboolean, const GLfloat*))
GL_DECLARE(void, glGenTextures, (GLsizei, GLuint*))
GL_DECLARE(void, glBindTexture, (GLenum, GLuint))
GL_DECLARE(void, glTexBuffer, (GLenum, GLenum, GLuint))
GL_DECLARE(void, glActiveTexture, (GLenum))
GL_DECLARE(void, glDeleteTextures, (GLsizei, const GLuint*))
GL_DECLARE(void, glDrawElementsInstanced, (GLenum, GLsizei, GLenum, const GLvoid*, GLsizei))
GL_DECLARE(void, glDrawArrays, (GLenum, GLint, GLsizei))
GL_DECLARE(void, glReadPixels, (GLint, GLint, GLsizei, GLsizei, GLenum, GLenum, GLvoid*))
GL_DECLARE(void, glPixelStorei, (GLenum, GLint))
GL_DECLARE(GLenum, glGetError, (void))

#undef GL_DECLARE

// Load all pointers through a get-proc-address callback (glfwGetProcAddress).
// Returns false if any required function is missing.
bool gl_load(void* (*get_proc)(const char*));
