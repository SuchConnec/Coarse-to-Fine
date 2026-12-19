      SUBROUTINE DUMP_COARSE_FORCE(NUMNOD,NCYCLE,TT,MS,A)
C-------------------------------------------------------------------
C     Force-probe hook: dump coarse-model total nodal force before
C     ACCELE divides A(:,N) by nodal mass.
C
C     Active only when file force_probe_mode.on exists in run dir.
C
C     File written in the run directory:
C       coarse_total_force.txt
C
C     Output columns:
C       cycle time node_id mass fx_total fy_total
C-------------------------------------------------------------------
#include      "implicit_f.inc"

      INTEGER NUMNOD,NCYCLE
      my_real TT
      my_real MS(*),A(3,*)

      INTEGER IOS,N
      LOGICAL PROBE_MODE,AUDIT
      LOGICAL INIT_DONE
      SAVE INIT_DONE
      DATA INIT_DONE /.FALSE./

      INQUIRE(FILE='force_probe_mode.on',EXIST=PROBE_MODE)
      INQUIRE(FILE='dump_total_force.on',EXIST=AUDIT)
      IF (.NOT.PROBE_MODE.AND..NOT.AUDIT) RETURN

      IF (.NOT.INIT_DONE) THEN
        OPEN(992,FILE='coarse_total_force.txt',STATUS='REPLACE',
     .       IOSTAT=IOS)
        IF (IOS.EQ.0) THEN
          WRITE(992,'(A)')
     .      '# cycle time node_id mass fx_total fy_total'
          CLOSE(992)
        ENDIF
        INIT_DONE = .TRUE.
      ENDIF

      OPEN(992,FILE='coarse_total_force.txt',STATUS='OLD',
     .     POSITION='APPEND',IOSTAT=IOS)
      IF (IOS.NE.0) RETURN

      DO N=1,NUMNOD
        WRITE(992,*) NCYCLE,TT,N,MS(N),A(1,N),A(2,N)
      ENDDO

      CLOSE(992)

      RETURN
      END
